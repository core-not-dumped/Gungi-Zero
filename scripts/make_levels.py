"""Elo 를 잰 기록에서 대국 화면의 난이도 단계를 만든다.

uv run python -m scripts.rate --checkpoint-dir <폴더> > <기록>
uv run python -m scripts.make_levels --elo-log <기록> --workers 9

게임은 기록의 것이고 단계는 `levels/<게임>.json` 에, 단계가 쓰는 가중치는 `levels/<게임>/` 에
복사해 저장한다.

맨 위 단계는 풀이가 있는 게임이면 완벽한 상대(기록의 세대들과 두어 점수를 잰다), 없으면 점수가
가장 높은 세대이고 Elo 를 잰 탐색 방식(기록의 `method`)으로 둔다. 그 아래 단계는 목표 점수(나노는
`LEVEL_TARGETS`, 그 밖은 `LEVEL_FIRST_TARGET` 부터 `LEVEL_TARGET_STEP` 간격이고 맨 위보다 조금
낮게 깎는다)마다 하나다. 기반 세대(점수가 가장 높은 세대와 이른 세대, `LEVEL_BASES`)를
`LEVEL_BASE_SIMULATIONS` 번 PUCT 로 탐색하게 하고, 어떤 확률로 1위 수 대신 그다음 몇 수 중
하나를 두게 한다(`LEVEL_WIDTHS`, `scripts.shared.players.runner_up_player`). 기반 세대와 넓이의
묶음마다 확률 몇 개로 랜덤 AI·맨 위 단계와 두어 점수를 잰다. 목표마다 그 점수를 맞출 수 있는
첫 묶음(좁은 것, 강한 세대가 먼저)을 쓰고, 오차(`LEVEL_TOLERANCE`) 밖이면 그 묶음의 확률을
어림해 다시 잰다.

풀이가 없는 게임은 기록의 점수(세대·탐색 AI·랜덤 AI)를 그대로 쓰고, 후보의 점수만 그 고정된
상대들에 맞춘다(`scripts.shared.levels.rating_against`). 후보는 기록에 탐색 AI
(`scripts.rate --search-depths`)가 있으면 탐색 AI 들과 맨 위와, 없으면 랜덤 AI 와 맨 위와 둔다.
모두 함께 맞추면 약한 후보가 랜덤 AI 를 전승하는 대진(가상 무승부로만 간격이 정해진다)이 기록의
점수를 끌어내린다 — 미니에서 맨 위 1614 가 1250 이 되었다(2026-12-02). 탐색 AI 는 후보를 재는
상대일 뿐 단계로 넣지 않는다(소유자 결정, 2026-12-02). 풀이가 있는 게임(나노)은 완벽한 상대의
점수를 재야 해서 모두 함께 맞춘다. 기반 세대의 이른 세대는 Elo 를 재지 않은 저장 세대여도 된다.
단계 파일은 점수 순이다.

`--workers` 가 1 보다 크면 대진을 프로세스 여럿에 나눠 둔다. 프로세스마다 torch 스레드는 하나다.
신경망이 두므로 `--device cuda`(기본)로 돌린다. 프로세스마다 CUDA 컨텍스트를 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ai.base import AI
from ai.checkpoint import generation_files
from ai.random_play import RandomAI
from eval.elo import PairScore, fit_elo
from eval.ladder import play_pair
from eval.perfect import PerfectAI
from scripts.shared.hyperparameters import (
    LEVEL_BASE_SIMULATIONS,
    LEVEL_BASES,
    LEVEL_FIRST_TARGET,
    LEVEL_FIXED_TARGETS,
    LEVEL_OPPONENTS,
    LEVEL_PROBABILITIES,
    LEVEL_REFINE_ROUNDS,
    LEVEL_TARGET_STEP,
    LEVEL_TOLERANCE,
    LEVEL_TOP_MARGIN,
    LEVEL_WIDTHS,
)
from scripts.shared.levels import (
    Level,
    LevelSet,
    capped_targets,
    family_for,
    levels_path,
    next_probability,
    pick_candidate,
    rating_against,
    save_levels,
    stepped_targets,
    with_copied_weights,
)
from scripts.shared.openings import OPENING_SETS, openings_for
from scripts.shared.players import (
    RANDOM,
    checkpoint_player,
    checkpoint_search,
    runner_up_player,
    search_number,
    search_player,
)
from scripts.shared.setups import SETUPS
from scripts.shared.solution import load_solution_of

# 완벽한 상대의 이름. 세대는 정수, 1위 대신 그다음 수를 두는 후보는 `("runner-up", 기반 세대,
# 후보 수, 방문 비율 문턱, 확률)` 이다.
PERFECT = "perfect"


def read_rating_log(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """`scripts.rate` 의 출력에서 설정 줄과 결과 줄을 꺼낸다. 없으면 `ValueError` 다."""
    settings = summary = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        values = json.loads(line)
        if "elo" in values:
            settings = values
        if "pairs" in values:
            summary = values
    if settings is None or summary is None:
        raise ValueError(f"{path} 에 끝까지 마친 Elo 기록이 없다")
    return settings, summary


class Table:
    """대진을 두는 데 필요한 것. 참가자(AI)는 처음 쓸 때 만들고, 프로세스마다 하나씩 둔다."""

    def __init__(
        self,
        game: str,
        files: dict[int, Path],
        simulations: int,
        base_simulations: int,
        solution: Path | None,
        openings: Sequence[Any],
        device: str,
        method: str,
    ) -> None:
        self._setup = SETUPS[game]
        self._files = files
        self._simulations = simulations
        self._method = method
        self._base_simulations = base_simulations
        self._solution_path = solution
        self._openings = openings
        self._device = device
        self._players: dict[Any, AI[Any, Any]] = {}
        self._searches: dict[int, Any] = {}
        self._solution: Any = None

    def play(self, pair: tuple[Any, Any]) -> PairScore[Any]:
        high, low = pair
        game = self._setup.game
        return play_pair(game, (high, self._player(high)), (low, self._player(low)), self._openings)

    def _network(self, generation: int, simulations: int) -> AI[Any, Any]:
        key = (generation, simulations)
        if key not in self._players:
            self._players[key] = checkpoint_player(
                self._setup,
                self._files[generation],
                simulations=simulations,
                device=self._device,
                method=self._method,
            )
        return self._players[key]

    def _player(self, name: Any) -> Callable[[int], AI[Any, Any]]:
        game = self._setup.game
        if name == RANDOM:
            return lambda index: RandomAI(game, index)
        if isinstance(name, int) and name < RANDOM:
            depth = -name
            return lambda index: search_player(self._setup, depth, seed=index)
        if name == PERFECT:
            if self._solution is None:
                assert self._solution_path is not None
                self._solution = load_solution_of(self._setup, self._solution_path)
            return lambda index: PerfectAI(self._solution, index)
        if isinstance(name, tuple):
            _, generation, runner_ups, min_share, probability = name
            if generation not in self._searches:
                self._searches[generation] = checkpoint_search(
                    self._setup,
                    self._files[generation],
                    simulations=self._base_simulations,
                    device=self._device,
                )
            search = self._searches[generation]
            width = {"runner_ups": runner_ups, "min_share": min_share}
            return lambda index: runner_up_player(search, probability, index, **width)
        ai = self._network(name, self._simulations)
        return lambda index: ai


# 일하는 프로세스의 `Table`. 부모 프로세스에서는 쓰지 않는다.
_table: Table | None = None


def _open_table(*arguments: Any) -> None:
    global _table
    # 프로세스 여럿이 코어를 나눠 쓴다.
    torch.set_num_threads(1)
    _table = Table(*arguments)


def _play_at_table(pair: tuple[Any, Any]) -> PairScore[Any]:
    assert _table is not None
    return _table.play(pair)


class Pairs:
    """대진을 둔다. 프로세스(와 그 안의 참가자)는 여러 번 부르는 동안 그대로 둔다."""

    def __init__(self, arguments: tuple[Any, ...], *, workers: int, stack: ExitStack) -> None:
        self._table = Table(*arguments) if workers == 1 else None
        self._pool: Executor | None = None
        if workers > 1:
            pool = ProcessPoolExecutor(workers, initializer=_open_table, initargs=arguments)
            self._pool = stack.enter_context(pool)
        self._played = 0
        self._started = time.perf_counter()

    def play(self, pairs: Sequence[tuple[Any, Any]]) -> list[PairScore[Any]]:
        if self._table is not None:
            scores = [self._report(self._table.play(pair)) for pair in pairs]
        else:
            assert self._pool is not None
            futures = [self._pool.submit(_play_at_table, pair) for pair in pairs]
            scores = [self._report(done.result()) for done in as_completed(futures)]
        return scores

    def _report(self, score: PairScore[Any]) -> PairScore[Any]:
        self._played += 1
        seconds = time.perf_counter() - self._started
        print(
            f"대진 {self._played}, {seconds:.0f}초: {score.player} 대 "
            f"{score.opponent} {score.wins}승 {score.draws}무 {score.losses}패",
            file=sys.stderr,
            flush=True,
        )
        return score


def solution_of(setup: Any, path: Path) -> Path | None:
    """이 게임의 풀이 파일이면 그 경로, 아니면(풀이가 없는 게임) `None`."""
    try:
        load_solution_of(setup, path)
    except (OSError, ValueError):
        return None
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Elo 난이도 단계를 만든다")
    parser.add_argument("--elo-log", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--targets", type=float, nargs="+", help="기본은 나노 고정값, 그 밖은 200 간격"
    )
    parser.add_argument("--tolerance", type=float, default=LEVEL_TOLERANCE)
    parser.add_argument("--workers", type=int, default=1, help="대진을 두는 프로세스 수")
    parser.add_argument("--output", type=Path, help="기본은 levels/<게임>.json")
    parser.add_argument(
        "--bases",
        type=int,
        nargs="+",
        help="가장 강한 세대와 함께 쓸 약한 기반 세대. 기본은 첫 저장 세대(`LEVEL_BASES`)",
    )
    args = parser.parse_args(argv)
    if args.tolerance <= 0:
        parser.error("--tolerance 는 0 보다 크다")
    if args.workers < 1:
        parser.error("--workers 는 1 이상이다")
    try:
        settings, summary = read_rating_log(args.elo_log)
        if "openings_from" not in settings["elo"]:
            raise ValueError("시작 판을 남기지 않은 옛 Elo 기록이다. Elo 를 다시 잰다")
        files = generation_files(Path(settings["checkpoint_dir"]))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    setup = SETUPS[settings["game"]]
    elo = settings["elo"]
    # 점수를 잰 것과 같은 시작 판이어야 점수를 한 축에 맞출 수 있다.
    # 묶음을 남기지 않은 기록은 그때 하나뿐이던 시험 시작 판이다.
    opening_set = elo.get("opening_set", OPENING_SETS[0])
    try:
        openings = openings_for(
            setup, elo["openings"], Path(elo["solution"]), opening_set_name=opening_set
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if openings.fingerprint != elo["openings_fingerprint"]:
        parser.error("Elo 를 잰 때와 시작 판이 다르다. Elo 를 다시 잰다")
    ratings: dict[int, float] = dict(summary["ratings"])
    # 점수가 같으면 나중 세대.
    strongest = max(ratings, key=lambda generation: (ratings[generation], generation))
    simulations = elo["simulations"]
    # 세대들을 Elo 를 잰 방식으로 둔다. 방식을 남기지 않은 기록은 PUCT 다.
    method = elo.get("method", "puct")
    search_depths: list[int] = elo.get("search_depths", [])
    base_simulations = min(LEVEL_BASE_SIMULATIONS, simulations)
    solution = solution_of(setup, Path(elo["solution"]))
    top_name: Any = strongest if solution is None else PERFECT
    # 풀이가 없으면 기록의 점수를 고정한다. 탐색 AI 의 번호는 `scripts.rate` 와 같다.
    fixed: dict[Any, float] | None = None
    if solution is None:
        fixed = {RANDOM: 0.0, **ratings}
        fixed.update((search_number(d), r) for d, r in summary.get("search_ratings", []))
    others = [search_number(d) for d in search_depths] if fixed and search_depths else [RANDOM]
    candidate_opponents = [*others, top_name]

    def rate(scores: Sequence[PairScore[Any]]) -> dict[Any, float]:
        if fixed is None:
            return fit_elo(scores, anchor=RANDOM, prior_draws=elo["prior_draws"])
        rated = dict(fixed)
        new = [score for score in scores[first_rated:] if score.player not in fixed]
        for name in dict.fromkeys(score.player for score in new):
            mine = [score for score in new if score.player == name]
            rated[name] = rating_against(mine, fixed, prior_draws=elo["prior_draws"])
        return rated

    scores: list[PairScore[Any]] = [PairScore(**pair) for pair in summary["pairs"]]
    first_rated = len(scores)
    arguments = (
        setup.name,
        files,
        simulations,
        base_simulations,
        solution,
        openings.positions,
        args.device,
        method,
    )
    saved = list(files)
    early = args.bases or [saved[i - 1] for i in LEVEL_BASES if i <= len(saved)]
    missing = sorted(set(early) - set(files))
    if missing:
        parser.error(f"체크포인트가 없는 기반 세대다: {missing}")
    bases = list(dict.fromkeys([strongest, *early]))
    # 앞의 것이 그럴듯하게 진다: 좁은 것이 먼저, 같은 넓이면 강한 세대가 먼저.
    families = [(base, *width) for width in LEVEL_WIDTHS for base in bases]
    measured: list[set[float]] = [set(LEVEL_PROBABILITIES) for _ in families]

    def runner_up_pairs(family: tuple[Any, ...], ps: Sequence[float]) -> list[tuple[Any, Any]]:
        return [(("runner-up", *family, p), other) for p in ps for other in candidate_opponents]

    with ExitStack() as stack:
        pairs = Pairs(arguments, workers=args.workers, stack=stack)
        first = [pair for f in families for pair in runner_up_pairs(f, LEVEL_PROBABILITIES)]
        if solution is not None:
            opponents = [saved[i - 1] for i in LEVEL_OPPONENTS if i <= len(saved)]
            first += [(PERFECT, other) for other in dict.fromkeys([RANDOM, *opponents, strongest])]
        scores += pairs.play(first)
        fitted = rate(scores)
        top_rating = fitted[top_name]
        wanted = args.targets or LEVEL_FIXED_TARGETS.get(setup.name)
        if wanted is None:
            wanted = stepped_targets(LEVEL_FIRST_TARGET, LEVEL_TARGET_STEP, top=top_rating)
        targets = capped_targets(wanted, top_rating, margin=LEVEL_TOP_MARGIN)

        def curves() -> list[dict[float, float]]:
            # 이번 바퀴에 더한 확률은 두기 전이라 점수가 없다.
            return [
                {p: fitted[name] for p in ps if (name := ("runner-up", *family, p)) in fitted}
                for family, ps in zip(families, measured, strict=True)
            ]

        def miss(target: float) -> float:
            number, p = pick_candidate(curves(), target, args.tolerance)
            return abs(fitted["runner-up", *families[number], p] - target)

        for _ in range(LEVEL_REFINE_ROUNDS):
            new: list[tuple[Any, Any]] = []
            for target in [t for t in targets if miss(t) > args.tolerance]:
                number = family_for(curves(), target, args.tolerance)
                guess = min(1.0, round(next_probability(curves()[number], target), 3))
                if guess not in measured[number]:
                    measured[number].add(guess)
                    new += runner_up_pairs(families[number], [guess])
            if not new:
                break
            scores += pairs.play(new)
            fitted = rate(scores)

    def runner_up_level(family: tuple[Any, ...], p: float) -> Level:
        generation, runner_ups, min_share = family
        rating = round(fitted["runner-up", *family, p], 1)
        path = str(files[generation])
        return Level(rating, "network", path, base_simulations, p, runner_ups, min_share)

    below: list[Level] = []
    for target in targets:
        number, p = pick_candidate(curves(), target, args.tolerance)
        level = runner_up_level(families[number], p)
        if abs(level.rating - target) > args.tolerance:
            print(
                f"{target:.0f} 점에 오차 안의 후보가 없어 {level.rating:.0f} 점을 쓴다",
                file=sys.stderr,
            )
        if level not in below:
            below.append(level)
    if solution is None:
        rating = round(fitted[strongest], 1)
        top = Level(rating, "network", str(files[strongest]), simulations, method=method)
    else:
        top = Level(round(fitted[PERFECT], 1), "perfect", str(solution))
    ordered = sorted((*below, top), key=lambda level: level.rating)
    output = args.output or levels_path(setup.name)
    # 가중치는 `levels/<게임>/` 에 복사해 둔다.
    levels = with_copied_weights(LevelSet(setup.name, tuple(ordered)), output.with_suffix(""))
    save_levels(levels, output)
    report = {
        "output": str(output),
        **asdict(levels),
        "targets": targets,
        "candidates": [
            asdict(runner_up_level(family, p))
            for family, ps in zip(families, measured, strict=True)
            for p in sorted(ps)
        ],
        "pairs": [asdict(score) for score in scores[first_rated:]],
    }
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
