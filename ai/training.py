"""세대 루프 (AlphaZero 의 동기 진행, gating 없음).

한 세대는 현재 신경망으로 N판 자가 대국 → 최근 K세대의 리플레이 버퍼(메모리) → M스텝 학습이다.
손실은 정책 교차 엔트로피 + 가치 평균제곱오차이고 옵티마이저는 Adam 이다.
"""

from __future__ import annotations

import random
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ai.checkpoint import (
    ResumeState,
    checkpoint_path,
    has_checkpoints,
    load_resume,
    save_network,
    save_resume,
)
from ai.logger import Logger
from ai.network import to_tensor
from ai.self_play import SelfPlayConfig, SelfPlayResult, TrainingSample
from ai.workers import SelfPlayWorkers
from games.base import Game, MoveT, Outcome, PositionT


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    """학습의 설정. 값은 게임마다 다르고 합성 루트가 고른다."""

    self_play: SelfPlayConfig
    # N: 한 세대의 자가 대국 수.
    episodes_per_generation: int
    # K: 리플레이 버퍼에 남기는 최근 세대 수. 지금 세대를 포함한다.
    buffer_generations: int
    # M: 한 세대의 학습 스텝 수.
    steps_per_generation: int
    # 스텝마다 버퍼에서 복원 추출하는 학습 샘플 수.
    batch_size: int
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # 몇 세대마다 체크포인트를 남기는지. 마지막 세대는 늘 남긴다.
    checkpoint_every: int = 1
    # 함께 두며 신경망 평가를 묶는 자가 대국 수. 1 이면 한 판씩 둔다.
    parallel_games: int = 1
    # 한 세대의 자가 대국에서 답을 기억하는 판 수의 상한. 0 이면 기억하지 않는다.
    evaluation_cache: int = 0
    # CUDA 에서 자가 대국의 평가를 기록해 재생한다 (`ai.graphed`). 다른 장치에서는 쓰지 않는다.
    cuda_graph: bool = False
    # 자가 대국을 나눠 두는 작업자 프로세스 수 (`ai.workers`). 1 이면 학습하는 프로세스에서 둔다.
    self_play_workers: int = 1
    # 자가 대국의 신경망 평가 장치. 없으면 학습 장치다.
    self_play_device: str | None = None

    def __post_init__(self) -> None:
        counts = (
            "episodes_per_generation",
            "buffer_generations",
            "steps_per_generation",
            "batch_size",
            "checkpoint_every",
            "parallel_games",
            "self_play_workers",
        )
        for name in counts:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} 은 1 이상이다: {getattr(self, name)}")
        if self.evaluation_cache < 0:
            raise ValueError(f"evaluation_cache 는 0 이상이다: {self.evaluation_cache}")


class ResumeError(ValueError):
    """학습을 이을 수 없다: 설정이 다르거나, 이을 상태가 없거나, 이미 끝까지 학습했다."""


def seed_everything(seed: int) -> None:
    """Python·numpy·torch 의 전역 난수를 고정한다. 신경망을 만들기 **전에** 부른다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(
    game: Game[PositionT, MoveT],
    network: torch.nn.Module,
    config: TrainingConfig,
    *,
    generations: int,
    logger: Logger,
    end_reason: Callable[[PositionT], str],
    checkpoint_dir: Path,
    seed: int,
    device: torch.device | str = "cpu",
    start_position: Callable[[random.Random], PositionT] | None = None,
    resume: bool = False,
    config_hash: str = "",
    logger_run_id: str | None = None,
) -> None:
    """`network`(`Network` 프로토콜을 따르는 모듈)를 `generations` 세대 학습시킨다.

    `network` 를 `device` 로 옮겨 그 자리에서 바꾸고, 평가 모드로 남긴다.
    `config.checkpoint_every` 세대마다와 마지막 세대의 `state_dict` 를 `checkpoint_dir` 에
    저장하고, 그곳에 이미 체크포인트가 있으면 시작하기 전에 `FileExistsError` 다. `end_reason` 은
    끝난 국면의 종료 사유 이름이다 — `Game` 은 답하지 않아 게임을 아는 쪽이 넘긴다.

    `start_position` 은 자가 대국 한 판을 시작할 국면을 고른다. 대국마다 한 번, 학습의 난수를
    받아 부른다. 없으면 모든 대국이 초기 국면에서 시작한다.

    체크포인트를 남길 때마다 같은 폴더의 `resume.pt`(`ai.checkpoint.ResumeState`)에 그 세대,
    optimizer, 학습 루프 난수, `config_hash`(부르는 쪽이 정한 설정의 요약), `logger_run_id` 를
    덮어쓴다. `resume` 이면 "체크포인트가 있으면 멈춤" 대신 그 세대의 가중치·optimizer·난수에서
    이어 `generations` 세대까지 학습한다. 이을 상태가 없거나, `config_hash` 가 저장한 값과 다르거나,
    이미 `generations` 세대까지 학습했으면 시작하기 전에 `ResumeError` 다. 리플레이 버퍼는 저장하지
    않아 빈 버퍼에서 다시 채운다 — 이어 한 학습은 끊기지 않은 학습과 가중치가 다를 수 있다.

    같은 시드, 같은 처음 가중치, 같은 설정은 CPU 에서 같은 세대 가중치를 만든다. `parallel_games` 를
    바꾸면 평가를 묶는 크기가 달라져 부동소수점 끝자리부터 갈릴 수 있다. `self_play_workers` 는
    대국마다의 시드와 시작 국면을 바꾸지 않는다 — 판을 따로따로 평가하는 신경망이면 같은 결과이고,
    실제 신경망은 작업자마다 묶는 크기가 달라 끝자리가 갈릴 수 있다.

    작업자 프로세스는 처음에 띄워 학습 내내 쓰고, 끝나거나 예외로 멈추면 닫는다.
    """
    resumed = _resumed_state(checkpoint_dir, config_hash, generations) if resume else None
    # 다른 학습의 세대가 섞이면 세대 사이의 비교가 조용히 틀린다.
    if resumed is None and has_checkpoints(checkpoint_dir):
        raise FileExistsError(f"이미 체크포인트가 있는 곳이다: {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if resumed is not None:
        weights = checkpoint_path(checkpoint_dir, resumed.generation)
        network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    network.to(device)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # 대국의 시드와 배치 추출이 모두 여기서 나온다.
    rng = random.Random(seed)
    first = 1
    if resumed is not None:
        optimizer.load_state_dict(resumed.optimizer)
        rng.setstate(resumed.rng_state)
        first = resumed.generation + 1
    buffer: deque[list[TrainingSample]] = deque(maxlen=config.buffer_generations)

    with SelfPlayWorkers(game, network, config, device=device) as workers:
        for generation in range(first, generations + 1):
            network.eval()
            games = draw_games(rng, config.episodes_per_generation, start_position)
            results, stats = workers.play(games)
            buffer.append([sample for result in results for sample in result.samples])
            samples = [sample for generation_samples in buffer for sample in generation_samples]
            losses = train_steps(network, optimizer, samples, config, rng, device)
            metrics = _loss_metrics(losses) | _self_play_metrics(results, end_reason)
            if config.evaluation_cache:
                metrics["self_play/remembered_fraction"] = 1 - stats.evaluated / stats.asked
            metrics["replay_buffer/samples"] = len(samples)
            # 저장하는 세대는 기록보다 체크포인트가 먼저 있도록 한다.
            if generation % config.checkpoint_every == 0 or generation == generations:
                save_network(network, checkpoint_dir, generation)
                state = ResumeState(
                    generation,
                    optimizer.state_dict(),
                    rng.getstate(),
                    config_hash,
                    logger_run_id,
                )
                save_resume(checkpoint_dir, state)
            logger.log(metrics, step=generation)


def _resumed_state(checkpoint_dir: Path, config_hash: str, generations: int) -> ResumeState:
    """이어 할 상태. 이을 수 없으면 `ResumeError` 다."""
    try:
        state = load_resume(checkpoint_dir)
    except FileNotFoundError as error:
        raise ResumeError(str(error)) from error
    if state.config_hash != config_hash:
        raise ResumeError(
            f"설정이 저장한 학습과 다르다 (저장 {state.config_hash[:8]}…, 지금 {config_hash[:8]}…)"
        )
    if not checkpoint_path(checkpoint_dir, state.generation).is_file():
        raise ResumeError(f"{state.generation}세대의 체크포인트가 없다: {checkpoint_dir}")
    if state.generation >= generations:
        raise ResumeError(f"이미 {state.generation}세대까지 학습했다 (--generations {generations})")
    return state


def draw_games(
    rng: random.Random,
    count: int,
    start_position: Callable[[random.Random], PositionT] | None,
) -> list[tuple[int, PositionT | None]]:
    """한 세대의 대국 `count` 판의 `(시드, 시작 국면)` 을 대국 순서로 먼저 뽑는다. 함께 두는 판 수와
    작업자 수가 난수의 순서를 바꾸지 않는다. 시작 국면을 고르지 않으면 난수를 쓰지 않는다."""
    games: list[tuple[int, PositionT | None]] = []
    for _ in range(count):
        start = None if start_position is None else start_position(rng)
        games.append((rng.getrandbits(63), start))
    return games


def train_steps(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    samples: Sequence[TrainingSample],
    config: TrainingConfig,
    rng: random.Random,
    device: torch.device | str,
) -> list[tuple[float, float]]:
    """한 세대의 학습: `samples` 에서 `rng` 로 복원 추출한 배치로 `config.steps_per_generation` 번
    학습한다. 스텝마다 바꾸기 전 가중치의 (정책 손실, 가치 손실)을 돌려주고 평가 모드로 남긴다."""
    network.train()
    losses = [
        _step(network, optimizer, rng.choices(samples, k=config.batch_size), device)
        for _ in range(config.steps_per_generation)
    ]
    network.eval()
    return losses


def _loss_metrics(losses: Sequence[tuple[float, float]]) -> dict[str, float]:
    policy, value = (sum(column) / len(losses) for column in zip(*losses, strict=True))
    return {"loss/total": policy + value, "loss/policy": policy, "loss/value": value}


def _step(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[TrainingSample],
    device: torch.device | str,
) -> tuple[float, float]:
    """배치 하나로 한 번 학습하고, 바꾸기 전 가중치의 (정책 손실, 가치 손실)을 돌려준다."""
    boards = to_tensor([sample.board for sample in batch], device)
    masks = to_tensor([sample.legal_mask for sample in batch], device)
    policies = to_tensor([sample.policy for sample in batch], device)
    targets = to_tensor([np.float32(sample.value) for sample in batch], device)

    logits, values = network(boards)
    # MCTS 처럼 합법수만의 softmax 다. 불법수는 -inf 대신 가장 작은 유한값으로 가려
    # `0 * log 0` 이 NaN 이 되지 않게 한다.
    masked = logits.masked_fill(~masks, torch.finfo(logits.dtype).min)
    policy_loss = -(policies * torch.log_softmax(masked, dim=1)).sum(dim=1).mean()
    value_loss = torch.nn.functional.mse_loss(values, targets)

    optimizer.zero_grad()
    (policy_loss + value_loss).backward()
    optimizer.step()
    return policy_loss.item(), value_loss.item()


def _self_play_metrics(
    results: Sequence[SelfPlayResult[Any, Any]], end_reason: Callable[[Any], str]
) -> dict[str, float]:
    """한 세대의 대국 길이, 결과 분포(판 수), 종료 사유(판 수). 없던 종료 사유는 빠진다."""
    lengths = [len(result.episode.moves) for result in results]
    metrics: dict[str, float] = {
        "self_play/length_mean": sum(lengths) / len(lengths),
        "self_play/length_min": min(lengths),
        "self_play/length_max": max(lengths),
    }
    outcomes = Counter(result.episode.outcome for result in results)
    for outcome in Outcome:
        metrics[f"self_play/outcome/{outcome.name.lower()}"] = outcomes[outcome]
    reasons = Counter(end_reason(result.episode.final_position) for result in results)
    for reason, count in reasons.items():
        metrics[f"self_play/end_reason/{reason}"] = count
    return metrics
