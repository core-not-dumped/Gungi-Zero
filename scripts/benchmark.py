"""자가 대국 한 세대와 학습의 속도를 고정한 조건에서 잰다 (3단계, `docs/speedup.md`).

uv run python -m scripts.benchmark [--game nano-gungi] [--workers 4] [--profile]
uv run python -m scripts.benchmark --method puct gumbel
uv run python -m scripts.benchmark --method gumbel --engine python rust

나노 군의는 학습된 체크포인트(`nano-long` 660세대), 미니 군의는 고정 시드로 만든 학습하지 않은
신경망(`--mini-checkpoint`·`--middle-checkpoint` 로 바꾼다)으로 둔다. 미들 군의는
`--game middle-gungi` 로 고를 때만 잰다. 시작 국면과 대국의 시드는 학습과 같은 방식
(`ai.training.draw_games`)으로 고정 시드에서 뽑는다. 같은 세대를 `--repeats` 번 두어 가장 빠른
값을 쓴다. 학습은 그 세대의 학습 샘플로 `steps_per_generation` 스텝이고, 매번 같은 가중치의
복사본에서 시작한다.

게임마다 JSON 한 줄을 찍고, 끝에 사람이 읽는 표를 찍는다. `--profile` 은 속도 대신 cProfile 로
룰 엔진·MCTS 트리·게임 어댑터·torch·학습·그 밖의 몫을 낸다 — 프로파일은 시간을 늘리므로 속도
수치와 따로 돈다. 작업자 프로세스 안은 보지 못해 작업자 1개로만 돈다.

작업자 수의 기본은 학습 설정(`self_play_workers`)이다. 탐색 방식(`--method`)의 기본은 PUCT 이고,
Gumbel 은 같은 탐색 횟수에서 루트 노이즈와 temperature 수만 Gumbel 고유 값으로 바꾼다.
`--engine` 은 자가 대국을 두는 쪽(Python, Rust)이고 Rust 는 Gumbel 만 둔다.

측정은 컴퓨터를 비워 두고 한다. 다른 프로그램이 돌면 몇십 % 흔들린다.
"""

from __future__ import annotations

import argparse
import copy
import cProfile
import json
import pstats
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from ai.checkpoint import load_network
from ai.network import PRECISIONS
from ai.resnet import ResNet
from ai.training import SELF_PLAY_ENGINES, TrainingConfig, draw_games, seed_everything, train_steps
from ai.workers import SelfPlayWorkers
from scripts.shared.engines import self_player
from scripts.shared.self_play_starts import self_play_start
from scripts.shared.setups import SEARCH_METHODS, SETUPS, GameSetup, with_method

GAMES = ("nano-gungi", "mini-gungi", "middle-gungi")
# `--game` 을 주지 않을 때 재는 게임. 미들은 느려서 고를 때만 잰다.
DEFAULT_GAMES = ("nano-gungi", "mini-gungi")
NANO_CHECKPOINT = Path("checkpoints/nano-long/generation-0660.pt")
# 미니 군의의 신경망과 시작 국면·대국 시드를 뽑는 시드.
NETWORK_SEED = 0
GAMES_SEED = 0

# 프로파일의 몫. 파일 경로(또는 내장 함수 이름)로 나눈다. 앞의 것부터 맞춰 본다.
PARTS: tuple[tuple[str, Callable[[str], bool]], ...] = (
    ("rust", lambda where: "gungi_rust" in where),
    ("rules", lambda where: "/engine/" in where),
    ("mcts", lambda where: where.endswith(("/ai/mcts.py", "/ai/gumbel.py"))),
    ("adapter", lambda where: "/games/" in where),
    ("torch", lambda where: "torch" in where),
)
PART_NAMES = {
    "rust": "Rust",
    "rules": "룰 엔진",
    "mcts": "MCTS 트리",
    "adapter": "게임 어댑터",
    "torch": "torch",
    "training": "학습",
    "other": "그 밖",
}


@dataclass(frozen=True)
class Bench:
    """한 게임을 잴 준비: 고정한 신경망, 설정, 한 세대의 대국."""

    setup: GameSetup
    network: torch.nn.Module
    config: TrainingConfig
    games: list[tuple[int, Any]]


def prepare(
    name: str,
    config: TrainingConfig,
    *,
    episodes: int | None,
    device: str,
    checkpoint: Path | None,
) -> Bench:
    """`checkpoint` 가 없으면 고정 시드로 만든 학습하지 않은 신경망을 쓴다."""
    setup = SETUPS[name]
    if checkpoint is not None:
        network: torch.nn.Module = load_network(setup.game, checkpoint)
    else:
        seed_everything(NETWORK_SEED)
        network = ResNet(
            setup.game.tensor_shape,
            setup.game.action_space_size,
            setup.network,
            config.auxiliary_heads,
        )
    network.to(device).eval()
    start = self_play_start(setup)
    count = episodes or config.episodes_per_generation
    games = draw_games(random.Random(GAMES_SEED), count, start)
    return Bench(setup, network, replace(config, episodes_per_generation=count), games)


def _train_once(bench: Bench, samples: list[Any], device: str) -> float:
    """같은 가중치의 복사본을 한 세대만큼 학습하는 시간(초)."""
    trainee = copy.deepcopy(bench.network)
    optimizer = torch.optim.Adam(
        trainee.parameters(), lr=bench.config.learning_rate, weight_decay=bench.config.weight_decay
    )
    started = time.perf_counter()
    train_steps(trainee, optimizer, samples, bench.config, random.Random(GAMES_SEED), device)
    return time.perf_counter() - started


def _workers(bench: Bench, device: str) -> SelfPlayWorkers[Any, Any]:
    player = self_player(bench.setup.game, bench.config)
    return SelfPlayWorkers(
        bench.setup.game, bench.network, bench.config, device=device, player=player
    )


def measure(bench: Bench, *, repeats: int, device: str) -> dict[str, Any]:
    """`repeats` 번 두고 학습해 가장 빠른 값과 세대의 통계."""
    started = time.perf_counter()
    with _workers(bench, device) as workers:
        startup = time.perf_counter() - started
        self_play: list[float] = []
        training: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            results, stats = workers.play(bench.games)
            self_play.append(time.perf_counter() - started)
            samples = [sample for result in results for sample in result.samples]
            training.append(_train_once(bench, samples, device))
    moves = sum(len(result.episode.moves) for result in results)
    return {
        "self_play_seconds": min(self_play),
        "training_seconds": min(training),
        "ms_per_move": 1000 * min(self_play) / moves,
        "moves": moves,
        "mean_batch": stats.evaluated / stats.calls,
        "remembered_fraction": 1 - stats.evaluated / stats.asked,
        "worker_startup_seconds": startup,
        "self_play_runs": self_play,
        "training_runs": training,
    }


def _part(where: str) -> str:
    for name, matches in PARTS:
        if matches(where):
            return name
    return "other"


def _profiled_parts(profile: cProfile.Profile) -> dict[str, float]:
    """함수마다 자기 안에서 쓴 시간(tottime)을 몫별로 더한다."""
    parts = dict.fromkeys(PART_NAMES, 0.0)
    stats: dict[tuple[str, int, str], tuple[Any, ...]] = pstats.Stats(profile).stats  # type: ignore[attr-defined]
    for (filename, _, function), (_, _, tottime, *_) in stats.items():
        where = filename.replace("\\", "/") if filename != "~" else function
        parts[_part(where)] += tottime
    return parts


def profile(bench: Bench, *, device: str) -> dict[str, Any]:
    """한 세대와 그 학습을 cProfile 로 재어 몫을 낸다."""
    if bench.config.self_play_workers != 1:
        raise ValueError("프로파일은 작업자 프로세스 안을 보지 못한다. --workers 1 로 돈다")
    with _workers(bench, device) as workers:
        playing = cProfile.Profile()
        results, _ = playing.runcall(workers.play, bench.games)
    samples = [sample for result in results for sample in result.samples]
    training = cProfile.Profile()
    training.runcall(_train_once, bench, samples, device)
    parts = _profiled_parts(playing)
    parts["training"] = sum(_profiled_parts(training).values())
    total = sum(parts.values())
    return {"profile_seconds": total, "shares": {name: parts[name] / total for name in parts}}


def render_table(rows: Sequence[dict[str, Any]]) -> str:
    """측정마다 한 줄의 마크다운 표."""
    if "shares" in rows[0]:
        header = "| 게임 | 방식 | 엔진 | " + " | ".join(PART_NAMES.values()) + " |"
        lines = [header, "| --- | --- | --- |" + " ---: |" * len(PART_NAMES)]
        for row in rows:
            shares = " | ".join(f"{100 * row['shares'][name]:.0f}%" for name in PART_NAMES)
            lines.append(f"| {row['game']} | {row['method']} | {row['engine']} | {shares} |")
        return "\n".join(lines) + "\n"
    lines = [
        "| 게임 | 방식 | 엔진 | 정밀도 | 작업자 | 동시 판 | 장치 | 자가 대국 초/세대 | 학습 초/세대 "
        "| ms/수 | 평균 묶음 | 답 기억 |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['game']} | {row['method']} | {row['engine']} | {row['precision']} "
            f"| {row['workers']} | {row['parallel']} "
            f"| {row['self_play_device']} "
            f"| {row['self_play_seconds']:.2f} | {row['training_seconds']:.2f} "
            f"| {row['ms_per_move']:.2f} | {row['mean_batch']:.1f} "
            f"| {100 * row['remembered_fraction']:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def _describe(bench: Bench, device: str) -> dict[str, Any]:
    config = bench.config
    return {
        "game": bench.setup.name,
        "method": config.self_play.method,
        "engine": config.self_play_engine,
        "precision": config.precision,
        "episodes": config.episodes_per_generation,
        "workers": config.self_play_workers,
        "parallel": config.parallel_games,
        "cache": config.evaluation_cache,
        "cuda_graph": config.cuda_graph,
        "device": device,
        "self_play_device": config.self_play_device or device,
        "simulations": config.self_play.simulations,
        "steps": config.steps_per_generation,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="자가 대국과 학습의 속도 측정")
    parser.add_argument("--game", choices=GAMES, action="append")
    parser.add_argument(
        "--workers", type=int, nargs="+", help="작업자 프로세스 수. 여럿이면 차례로 잰다"
    )
    parser.add_argument("--parallel", type=int, help="작업자마다 함께 두는 판 수")
    parser.add_argument("--cache", type=int, help="답을 기억하는 판 수의 상한. 0 은 끈다")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device, help="학습 장치")
    parser.add_argument(
        "--self-play-device", nargs="+", help="자가 대국의 평가 장치. 여럿이면 차례로 잰다"
    )
    parser.add_argument("--episodes", type=int, help="한 세대의 대국 수 (기본: 학습 설정)")
    parser.add_argument("--simulations", type=int, help="탐색 횟수 (기본: 학습 설정)")
    parser.add_argument("--steps", type=int, help="학습 스텝 수 (기본: 학습 설정)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--method",
        choices=SEARCH_METHODS,
        nargs="+",
        default=[SEARCH_METHODS[0]],
        help="탐색 방식. 여럿이면 차례로 잰다",
    )
    parser.add_argument(
        "--engine",
        choices=SELF_PLAY_ENGINES,
        nargs="+",
        default=[SELF_PLAY_ENGINES[0]],
        help="자가 대국을 두는 쪽. 여럿이면 차례로 잰다",
    )
    parser.add_argument(
        "--precision",
        choices=PRECISIONS,
        nargs="+",
        help="자가 대국 평가와 학습의 계산 정밀도. 여럿이면 차례로 잰다 (기본: 학습 설정)",
    )
    parser.add_argument("--nano-checkpoint", type=Path, default=NANO_CHECKPOINT)
    # 미니 군의는 학습한 체크포인트가 아직 없다. 생기면(5단계) 대국 길이가 달라져 다시 잰다.
    parser.add_argument("--mini-checkpoint", type=Path, help="없으면 학습하지 않은 신경망")
    parser.add_argument("--middle-checkpoint", type=Path, help="없으면 학습하지 않은 신경망")
    args = parser.parse_args(argv)

    rows = []
    for name in args.game or DEFAULT_GAMES:
        config = SETUPS[name].training
        changes = {
            "parallel_games": args.parallel,
            "evaluation_cache": args.cache,
            "cuda_graph": args.cuda_graph,
        }
        config = replace(
            config, **{key: value for key, value in changes.items() if value is not None}
        )
        if args.simulations is not None:
            config = replace(
                config, self_play=replace(config.self_play, simulations=args.simulations)
            )
        if args.steps is not None:
            config = replace(config, steps_per_generation=args.steps)
        # 시작 국면 목록은 나노 군의에서 몇 분이 걸려 조합마다 다시 만들지 않는다.
        prepared = prepare(
            name,
            config,
            episodes=args.episodes,
            device=args.device,
            checkpoint={
                "nano-gungi": args.nano_checkpoint,
                "mini-gungi": args.mini_checkpoint,
                "middle-gungi": args.middle_checkpoint,
            }[name],
        )
        # 프로파일은 작업자 프로세스 안을 보지 못해 따로 정하지 않으면 작업자 1개다.
        default_workers = 1 if args.profile else config.self_play_workers
        runs = [
            (method, engine, workers, evaluation_device, precision)
            for method in args.method
            for engine in args.engine
            for workers in args.workers or [default_workers]
            for evaluation_device in args.self_play_device or [config.self_play_device]
            for precision in args.precision or [config.precision]
        ]
        for method, engine, workers, evaluation_device, precision in runs:
            searched = with_method(replace(prepared.setup, training=prepared.config), method)
            # 실행마다 신경망을 새로 복사한다. bf16 은 가중치를 `channels_last` 로 바꿔 두므로, 같은
            # 신경망을 쓰면 뒤의 fp32 실행이 느려진다.
            bench = replace(
                prepared,
                network=copy.deepcopy(prepared.network),
                config=replace(
                    searched.training,
                    self_play_engine=engine,
                    self_play_workers=workers,
                    self_play_device=evaluation_device,
                    precision=precision,
                ),
            )
            row = _describe(bench, args.device)
            if args.profile:
                row |= profile(bench, device=args.device)
            else:
                row |= measure(bench, repeats=args.repeats, device=args.device)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            rows.append(row)
    print()
    print(render_table(rows), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
