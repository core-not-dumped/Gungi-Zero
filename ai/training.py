"""세대 루프 (AlphaZero 의 동기 진행, gating 없음).

한 세대는 현재 신경망으로 N판 자가 대국 → 최근 K세대의 리플레이 버퍼(메모리) → M스텝 학습이다.
손실은 정책 교차 엔트로피 + 가치 평균제곱오차에 켠 보조 머리의 손실을 더한 것이고(`ai.losses`),
옵티마이저는 Adam 이다.
"""

from __future__ import annotations

import math
import random
from collections import Counter, deque
from collections.abc import Callable, Collection, Hashable, Sequence
from dataclasses import dataclass
from itertools import accumulate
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
from ai.losses import batch_losses, check_heads
from ai.network import AuxiliaryHeads
from ai.regret import RegretBuffer, RegretStarts
from ai.self_play import SampleExtras, SelfPlayConfig, SelfPlayResult, TrainingSample
from ai.weight_average import WeightAverage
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

    # 아래는 켜고 끄는 학습 방법이다 (`.scratch/training-methods`). 모두 꺼져 있으면 AlphaZero 의
    # 기본 학습이다.
    # M1: 정책 타깃을 1/4 제곱해 다시 나눈 값을 배우는 머리의 손실 가중. 0 이면 끈다.
    soft_policy_weight: float = 0.0
    # M2: 상대의 다음 수를 배우는 머리의 손실 가중. 0 이면 끈다.
    opponent_policy_weight: float = 0.0
    # M3: 짧은 시야의 가치를 배우는 머리의 손실 가중. 0 이면 끈다. 시야마다의 오차를 더해 곱한다.
    short_value_weight: float = 0.0
    # M3: 시야마다 평균 몇 수 앞을 보는지.
    short_value_horizons: tuple[float, ...] = (3.0, 10.0)
    # M4: 가치 타깃에 섞는 탐색 가치의 비율. 0 이면 최종 결과만 쓴다.
    value_mix: float = 0.0
    # M5: 학습 샘플을 뽑는 무게 가운데 놀란 정도에 비례하는 몫. 0 이면 고르게 뽑는다. Gumbel 에만
    # 쓴다 — PUCT 의 사전 확률에는 루트 노이즈가 섞여 있다.
    surprise_fraction: float = 0.0
    # M6: 학습률을 cosine 모양으로 몇 세대에 걸쳐 내리는지. 0 이면 내리지 않는다.
    learning_rate_decay_generations: int = 0
    # M6: 다 내린 학습률이 `learning_rate` 의 몇 배인지.
    learning_rate_final_fraction: float = 0.1
    # M7: 자가 대국과 체크포인트에 쓰는 가중치 평균이 스텝마다 남기는 비율. 0 이면 평균 내지 않는다.
    # 학습 초반에는 더 빨리 따라간다 (`ai.weight_average`).
    weight_average_decay: float = 0.0
    # M9: 많이 틀린 국면의 보관함에서 시작하는 자가 대국의 비율. 0 이면 끈다. Gumbel 에만 쓴다.
    regret_start_fraction: float = 0.0
    # M9: 보관함에 담는 국면 수.
    regret_buffer_size: int = 100
    # M9: 보관함에서 틀린 정도의 `1 / 이 값` 제곱에 비례해 뽑는다.
    regret_temperature: float = 0.1
    # M9: 거기서 시작한 대국이 끝나면 새 값에 두는 무게.
    regret_update: float = 0.5

    def __post_init__(self) -> None:
        counts = (
            "episodes_per_generation",
            "buffer_generations",
            "steps_per_generation",
            "batch_size",
            "checkpoint_every",
            "parallel_games",
            "self_play_workers",
            "regret_buffer_size",
        )
        for name in counts:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} 은 1 이상이다: {getattr(self, name)}")
        if self.evaluation_cache < 0:
            raise ValueError(f"evaluation_cache 는 0 이상이다: {self.evaluation_cache}")
        for name in ("soft_policy_weight", "opponent_policy_weight", "short_value_weight"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} 는 0 이상의 유한한 값이다: {getattr(self, name)}")
        horizons = self.short_value_horizons
        if not horizons or not all(1 <= horizon < math.inf for horizon in horizons):
            raise ValueError(f"short_value_horizons 는 1 이상의 유한한 값들이다: {horizons}")
        if len({f"{horizon:g}" for horizon in horizons}) < len(horizons):
            raise ValueError(f"short_value_horizons 에 같은 값이 있다: {horizons}")
        if not 0 <= self.value_mix <= 1:
            raise ValueError(f"value_mix 는 0 과 1 사이다: {self.value_mix}")
        if not 0 <= self.surprise_fraction <= 1:
            raise ValueError(f"surprise_fraction 은 0 과 1 사이다: {self.surprise_fraction}")
        if self.surprise_fraction and self.self_play.gumbel is None:
            raise ValueError("surprise_fraction 은 Gumbel 자가 대국에만 쓴다")
        if self.learning_rate_decay_generations < 0:
            raise ValueError(
                "learning_rate_decay_generations 는 0 이상이다: "
                f"{self.learning_rate_decay_generations}"
            )
        if not 0 < self.learning_rate_final_fraction <= 1:
            raise ValueError(
                "learning_rate_final_fraction 은 0 보다 크고 1 이하다: "
                f"{self.learning_rate_final_fraction}"
            )
        if not 0 <= self.weight_average_decay < 1:
            raise ValueError(
                f"weight_average_decay 는 0 이상 1 미만이다: {self.weight_average_decay}"
            )
        if not 0 <= self.regret_start_fraction <= 1:
            raise ValueError(
                f"regret_start_fraction 은 0 과 1 사이다: {self.regret_start_fraction}"
            )
        if not 0 < self.regret_temperature < math.inf:
            raise ValueError(
                f"regret_temperature 는 0 보다 큰 유한한 값이다: {self.regret_temperature}"
            )
        if not 0 <= self.regret_update <= 1:
            raise ValueError(f"regret_update 는 0 과 1 사이다: {self.regret_update}")
        if self.regret_start_fraction and self.self_play.gumbel is None:
            raise ValueError("regret_start_fraction 은 Gumbel 자가 대국에만 쓴다")

    @property
    def auxiliary_heads(self) -> AuxiliaryHeads:
        """켠 방법이 쓰는 보조 머리."""
        return AuxiliaryHeads(
            soft_policy=self.soft_policy_weight > 0,
            opponent_policy=self.opponent_policy_weight > 0,
            short_values=len(self.short_value_horizons) if self.short_value_weight > 0 else 0,
        )

    @property
    def sample_extras(self) -> SampleExtras:
        """켠 방법이 학습 샘플에서 읽는 정보."""
        return SampleExtras(
            opponent_policy=self.opponent_policy_weight > 0,
            short_value_horizons=self.short_value_horizons if self.short_value_weight > 0 else (),
            search_value=self.value_mix > 0,
            surprise=self.surprise_fraction > 0,
        )

    def learning_rate_at(self, generation: int) -> float:
        """`generation` 세대(1 부터)의 학습률. 세대 번호로만 정해 이어 하거나 늘려도 같다.

        1세대는 `learning_rate`, `1 + learning_rate_decay_generations` 세대부터는 끝 값이다.
        """
        if not self.learning_rate_decay_generations:
            return self.learning_rate
        progress = min(1.0, (generation - 1) / self.learning_rate_decay_generations)
        final = self.learning_rate_final_fraction
        fraction = final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2
        return self.learning_rate * fraction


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
    excluded_starts: Collection[Hashable] = (),
    resume: bool = False,
    config_hash: str = "",
    logger_run_id: str | None = None,
) -> None:
    """`network`(`Network` 프로토콜을 따르는 모듈)를 `generations` 세대 학습시킨다.

    `network` 를 `device` 로 옮겨 그 자리에서 바꾸고, 마지막 세대의 가중치와 평가 모드로 남긴다.
    배울 보조 머리(`config.auxiliary_heads`)가 `network` 의 것과 다르면 시작하기 전에
    `ValueError` 다.

    `config.checkpoint_every` 세대마다와 마지막 세대의 `state_dict` 를 `checkpoint_dir` 에
    저장하고, 그곳에 이미 체크포인트가 있으면 시작하기 전에 `FileExistsError` 다. `end_reason` 은
    끝난 국면의 종료 사유 이름이다 — `Game` 은 답하지 않아 게임을 아는 쪽이 넘긴다.

    `config.weight_average_decay` 를 켜면 자가 대국과 체크포인트는 가중치 평균을 쓰고, 학습은 평균
    내지 않은 가중치로 잇는다. 둘 다 이어 하기에 남는다.

    `start_position` 은 자가 대국 한 판을 시작할 국면을 고른다. 보관함에서 시작하지 않는 대국마다
    한 번, 학습의 난수를 받아 부른다. 없으면 초기 국면에서 시작한다.
    `config.regret_start_fraction` 을 켜면 그 비율의 대국은 많이 틀린 국면의 보관함에서
    시작한다(`ai.regret`). `board_key` 가 `excluded_starts` 에 있는 국면은 보관함에 넣지 않는다.

    한 세대에 학습 샘플이 하나도 없으면 `ValueError` 다. 크게 탐색한 수가 없으면 그렇게 된다(M12).

    체크포인트를 남길 때마다 같은 폴더의 `resume.pt`(`ai.checkpoint.ResumeState`)에 그 세대,
    optimizer, 학습 루프 난수, `config_hash`(부르는 쪽이 정한 설정의 요약), `logger_run_id`, 가중치
    평균을 켰으면 평균 내지 않은 가중치를 덮어쓴다.

    `resume` 이면 "체크포인트가 있으면 멈춤" 대신 그 세대의 가중치·optimizer·난수에서 이어
    `generations` 세대까지 학습한다. 이을 상태가 없거나, `config_hash` 가 저장한 값과 다르거나, 이미
    `generations` 세대까지 학습했으면 시작하기 전에 `ResumeError` 다. 리플레이 버퍼와 많이 틀린
    국면의 보관함은 저장하지 않아 비운 채 다시 채운다 — 이어 한 학습은 끊기지 않은 학습과 가중치가
    다를 수 있다.

    같은 시드, 같은 처음 가중치, 같은 설정은 CPU 에서 같은 세대 가중치를 만든다. `parallel_games` 를
    바꾸면 평가를 묶는 크기가 달라져 부동소수점 끝자리부터 갈릴 수 있다. `self_play_workers` 는
    대국마다의 시드와 시작 국면을 바꾸지 않는다 — 판을 따로따로 평가하는 신경망이면 같은 결과이고,
    실제 신경망은 작업자마다 묶는 크기가 달라 끝자리가 갈릴 수 있다.

    작업자 프로세스는 처음에 띄워 학습 내내 쓰고, 끝나거나 예외로 멈추면 닫는다.
    """
    check_heads(network, config)
    resumed = _resumed_state(checkpoint_dir, config_hash, generations) if resume else None
    # 다른 학습의 세대가 섞이면 세대 사이의 비교가 조용히 틀린다.
    if resumed is None and has_checkpoints(checkpoint_dir):
        raise FileExistsError(f"이미 체크포인트가 있는 곳이다: {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if resumed is not None:
        saved = checkpoint_path(checkpoint_dir, resumed.generation)
        network.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True))
    network.to(device)
    # 저장한 세대의 가중치에서 평균을 시작하고, 학습은 평균 내지 않은 가중치로 잇는다.
    average = None
    if config.weight_average_decay:
        average = WeightAverage(
            network,
            config.weight_average_decay,
            steps=0 if resumed is None else resumed.generation * config.steps_per_generation,
        )
        if resumed is not None:
            assert resumed.raw_weights is not None
            network.load_state_dict(resumed.raw_weights)
    # 자가 대국을 두고 체크포인트로 남기는 신경망.
    published = network if average is None else average.network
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
    # 세대마다 학습 샘플을 뽑는 무게. `buffer` 와 같은 순서이고, 고르게 뽑으면 비어 있다.
    buffer_weights: deque[list[float]] = deque(maxlen=config.buffer_generations)
    regret_starts = _regret_starts(game, config, start_position, excluded_starts)
    choose_start = start_position if regret_starts is None else regret_starts.choose

    with SelfPlayWorkers(game, published, config, device=device) as workers:
        for generation in range(first, generations + 1):
            published.eval()
            games = draw_games(rng, config.episodes_per_generation, choose_start)
            results, stats = workers.play(
                games, simulations=config.self_play.simulations_at(generation)
            )
            buffer.append([sample for result in results for sample in result.samples])
            if not buffer[-1]:
                raise ValueError(f"{generation}세대에 학습 샘플이 하나도 없다")
            samples = [sample for generation_samples in buffer for sample in generation_samples]
            if config.surprise_fraction:
                buffer_weights.append(
                    [
                        weight
                        for result in results
                        for weight in surprise_weights(result.samples, config.surprise_fraction)
                    ]
                )
            learning_rate = config.learning_rate_at(generation)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            losses = train_steps(
                network,
                optimizer,
                samples,
                config,
                rng,
                device,
                weights=[weight for weights in buffer_weights for weight in weights] or None,
                after_step=None if average is None else average.update,
            )
            metrics = _loss_metrics(losses) | _self_play_metrics(results, end_reason)
            metrics["training/learning_rate"] = learning_rate
            if regret_starts is not None:
                metrics |= regret_starts.learn(results)
            if config.evaluation_cache:
                metrics["self_play/remembered_fraction"] = 1 - stats.evaluated / stats.asked
            metrics["replay_buffer/samples"] = len(samples)
            # 저장하는 세대는 기록보다 체크포인트가 먼저 있도록 한다.
            if generation % config.checkpoint_every == 0 or generation == generations:
                save_network(published, checkpoint_dir, generation)
                state = ResumeState(
                    generation,
                    optimizer.state_dict(),
                    rng.getstate(),
                    config_hash,
                    logger_run_id,
                    raw_weights=None if average is None else dict(network.state_dict()),
                )
                save_resume(checkpoint_dir, state)
            logger.log(metrics, step=generation)
    if average is not None:
        network.load_state_dict(average.network.state_dict())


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


def _regret_starts(
    game: Game[PositionT, MoveT],
    config: TrainingConfig,
    start_position: Callable[[random.Random], PositionT] | None,
    excluded: Collection[Hashable],
) -> RegretStarts[PositionT, MoveT] | None:
    """빈 보관함으로 시작하는 M9 의 시작 규칙. 끄면 `None` 이다."""
    if not config.regret_start_fraction:
        return None
    buffer: RegretBuffer[PositionT] = RegretBuffer(
        size=config.regret_buffer_size,
        temperature=config.regret_temperature,
        update=config.regret_update,
    )
    return RegretStarts(
        game,
        buffer,
        fraction=config.regret_start_fraction,
        otherwise=start_position,
        excluded=excluded,
    )


def draw_games(
    rng: random.Random,
    count: int,
    start_position: Callable[[random.Random], PositionT | None] | None,
) -> list[tuple[int, PositionT | None]]:
    """한 세대의 대국 `count` 판의 `(시드, 시작 국면)` 을 대국 순서로 먼저 뽑는다. 함께 두는 판 수와
    작업자 수가 난수의 순서를 바꾸지 않는다. 시작 국면을 고르지 않으면 난수를 쓰지 않는다."""
    games: list[tuple[int, PositionT | None]] = []
    for _ in range(count):
        start = None if start_position is None else start_position(rng)
        games.append((rng.getrandbits(63), start))
    return games


def surprise_weights(samples: Sequence[TrainingSample], fraction: float) -> list[float]:
    """한 대국의 학습 샘플을 뽑는 무게: `(1 - fraction) + fraction x (놀란 정도 / 그 평균)`.

    KataGo 처럼 대국 안에서만 무게를 나눈다. 대국마다 평균이 1 이라 대국끼리는 샘플 수에 비례해
    뽑힌다. 놀란 정도가 모두 0 이면 모두 1 이고, 샘플이 없는 대국(M12)은 비어 있다.
    """
    surprises: list[float] = []
    for sample in samples:
        assert sample.surprise is not None
        surprises.append(sample.surprise)
    if not surprises:
        return []
    mean = sum(surprises) / len(surprises)
    if not mean:
        return [1.0] * len(surprises)
    return [(1 - fraction) + fraction * (surprise / mean) for surprise in surprises]


def train_steps(
    network: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    samples: Sequence[TrainingSample],
    config: TrainingConfig,
    rng: random.Random,
    device: torch.device | str,
    *,
    weights: Sequence[float] | None = None,
    after_step: Callable[[], None] | None = None,
) -> list[dict[str, float]]:
    """한 세대의 학습: `samples` 에서 `rng` 로 복원 추출한 배치로 `config.steps_per_generation` 번
    학습한다. 스텝마다 바꾸기 전 가중치의 손실을 돌려주고 평가 모드로 남긴다.

    손실의 이름은 `total` 과 머리의 이름(`ai.losses.Losses.parts`)이다. 머리마다의 손실은
    손실 가중을 곱하기 전의 값이다. `weights` 는 샘플마다 뽑는 무게이고 없으면 고르게 뽑는다.
    `after_step` 은 스텝마다 가중치를 바꾼 뒤 부른다.
    """
    check_heads(network, config)
    cumulative = None if weights is None else list(accumulate(weights))
    network.train()
    losses: list[dict[str, float]] = []
    for _ in range(config.steps_per_generation):
        batch = rng.choices(samples, cum_weights=cumulative, k=config.batch_size)
        step = batch_losses(network, batch, config, device)
        optimizer.zero_grad()
        step.total.backward()
        optimizer.step()
        if after_step is not None:
            after_step()
        losses.append(step.as_floats())
    network.eval()
    return losses


def _loss_metrics(losses: Sequence[dict[str, float]]) -> dict[str, float]:
    """손실마다 그것이 있는 스텝의 평균."""
    names = dict.fromkeys(name for step in losses for name in step)
    metrics: dict[str, float] = {}
    for name in names:
        values = [step[name] for step in losses if name in step]
        metrics[f"loss/{name}"] = sum(values) / len(values)
    return metrics


def _self_play_metrics(
    results: Sequence[SelfPlayResult[Any, Any]], end_reason: Callable[[Any], str]
) -> dict[str, float]:
    """한 세대의 대국 길이, 수마다의 평균 탐색 횟수, 결과 분포(판 수), 종료 사유(판 수). 없던 종료
    사유는 빠진다."""
    lengths = [len(result.episode.moves) for result in results]
    metrics: dict[str, float] = {
        "self_play/length_mean": sum(lengths) / len(lengths),
        "self_play/length_min": min(lengths),
        "self_play/length_max": max(lengths),
        "self_play/simulations_mean": sum(result.simulations for result in results) / sum(lengths),
    }
    outcomes = Counter(result.episode.outcome for result in results)
    for outcome in Outcome:
        metrics[f"self_play/outcome/{outcome.name.lower()}"] = outcomes[outcome]
    reasons = Counter(end_reason(result.episode.final_position) for result in results)
    for reason, count in reasons.items():
        metrics[f"self_play/end_reason/{reason}"] = count
    return metrics
