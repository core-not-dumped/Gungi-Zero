"""자가 대국. 한 AI 가 자기 자신과 한 판을 두고 수마다 학습 샘플을 남긴다 (`CONTEXT.md`).

정책 타깃을 남겨야 해서 `play_episode` 를 쓰지 않고 자기 loop 를 둔다. 거울 증강은 하지 않는다
(ADR-0005).
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Generic, Protocol

import numpy as np
import numpy.typing as npt
import torch

from ai.batched import EvaluationCache, Steps, run_alone, run_batched
from ai.episode import Episode, value_for
from ai.gumbel import GumbelConfig, GumbelSearch
from ai.mcts import DEFAULT_C_PUCT, MCTS, RootNoise, Search, canonical_action_indices
from ai.network import Network
from games.base import Game, MoveT, Outcome, Player, PositionT


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """자가 대국의 설정. 값은 게임마다 다르고 합성 루트가 고른다.

    탐색 방식은 `gumbel` 이 있으면 Gumbel, 없으면 PUCT 다. PUCT 는 루트 노이즈를 늘 켜고 첫
    `exploration_moves` 수를 temperature 1 로 고른다. Gumbel 은 탐험을 Gumbel 노이즈가 맡아
    루트 노이즈와 temperature 수를 갖지 않는다 (ADR-0009). 어긋나면 만들 때 `ValueError` 다.
    """

    simulations: int
    root_noise: RootNoise | None = None
    # 대국의 첫 몇 수(양쪽을 합쳐 센다)를 temperature 1 로 고른다. 그 뒤는 0 이다.
    exploration_moves: int = 0
    c_puct: float = DEFAULT_C_PUCT
    gumbel: GumbelConfig | None = None

    def __post_init__(self) -> None:
        if self.gumbel is None:
            if self.root_noise is None:
                raise ValueError("PUCT 자가 대국은 루트 노이즈를 켠다")
            return
        if self.root_noise is not None:
            raise ValueError("Gumbel 자가 대국에는 루트 노이즈가 없다")
        if self.exploration_moves:
            raise ValueError(
                f"Gumbel 자가 대국에는 temperature 수가 없다: {self.exploration_moves}"
            )

    @property
    def method(self) -> str:
        """탐색 방식의 이름. `"puct"` 또는 `"gumbel"`."""
        return "puct" if self.gumbel is None else "gumbel"

    def search(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        *,
        seed: int | None,
        device: torch.device | str,
    ) -> Search[PositionT, MoveT]:
        """이 설정의 탐색. 대국 하나에 하나씩 만든다."""
        if self.gumbel is None:
            return MCTS(
                game,
                network,
                simulations=self.simulations,
                c_puct=self.c_puct,
                root_noise=self.root_noise,
                seed=seed,
                device=device,
            )
        return GumbelSearch(
            game,
            network,
            simulations=self.simulations,
            config=self.gumbel,
            seed=seed,
            device=device,
        )


@dataclass(frozen=True, slots=True)
class SampleExtras:
    """학습 샘플에 더 남길 정보. 쓰는 학습 방법이 켜졌을 때만 남긴다(`TrainingConfig`)."""

    opponent_policy: bool = False
    # 짧은 시야의 가치마다 평균 몇 수 앞을 보는지. 비면 남기지 않는다.
    short_value_horizons: tuple[float, ...] = ()
    search_value: bool = False
    # Gumbel 에서만 남는다 (`SearchResult.surprise`).
    surprise: bool = False


NO_EXTRAS = SampleExtras()


@dataclass(frozen=True, eq=False, slots=True)
class SparsePolicy:
    """행동 공간의 일부만 담은 행동 분포. 나머지 행동의 확률은 0 이다. 행동 공간 전체를 담으면
    버퍼가 몇 배로 커진다."""

    indices: npt.NDArray[np.int32]
    # `indices` 와 같은 순서다.
    probabilities: npt.NDArray[np.float32]

    @classmethod
    def over(cls, indices: Iterable[int], policy: npt.NDArray[np.float32]) -> SparsePolicy:
        """행동 공간 전체의 분포 `policy` 에서 `indices` 의 자리만. 인덱스가 커지는 순서다."""
        kept = np.sort(np.fromiter(indices, dtype=np.int32))
        return cls(kept, policy[kept])


@dataclass(frozen=True, eq=False)
class TrainingSample:
    """한 수에서 남기는 학습 데이터. 모두 그 국면의 **정규형** 프레임이다."""

    # `(C, H, W)` 정규형 입력.
    board: npt.NDArray[np.float32]
    # 합법수의 자리만 담은 정책 타깃. 탐색하지 않은 합법수도 확률 0 으로 들어 있어 `indices` 가 곧
    # 합법수다. PUCT 는 루트 노이즈의 영향이 든 방문 분포다.
    policy: SparsePolicy
    # 그 국면에서 둘 차례인 쪽 시점의 최종 결과. 승 +1, 무 0, 패 -1.
    value: float
    # 아래는 `SampleExtras` 가 고른 것만 채운다.
    # 다음 수의 정책 타깃을 **이** 국면의 정규형 프레임으로 옮긴 것. 마지막 수에는 없다.
    opponent_policy: SparsePolicy | None = None
    # 시야마다 짧은 시야의 가치. 둘 차례인 쪽 시점이다.
    short_values: tuple[float, ...] = ()
    # 탐색 가치 (`SearchResult.search_value`). 둘 차례인 쪽 시점이다.
    search_value: float | None = None
    # 놀란 정도 (`SearchResult.surprise`).
    surprise: float | None = None


@dataclass(frozen=True, eq=False)
class SelfPlayResult(Generic[PositionT, MoveT]):
    """자가 대국 한 판. `samples[i]` 는 `episode.moves[i]` 를 둔 국면의 것이다."""

    episode: Episode[PositionT, MoveT]
    samples: tuple[TrainingSample, ...]


@dataclass(frozen=True, eq=False)
class Turn(Generic[PositionT]):
    """나중에야 아는 것(가치 타깃, 다음 수의 정책 타깃)이 빠진 학습 샘플."""

    position: PositionT
    board: npt.NDArray[np.float32]
    policy: SparsePolicy
    # 둔 쪽 시점이다.
    search_value: float
    surprise: float | None


class SelfPlayer(Protocol):
    """자가 대국 여러 판을 두는 쪽. `play_self_play_episodes` 와 같은 모양이고 같은 결과를 낸다.

    합성 루트가 골라 `ai.training.train` 에 주입한다 (ADR-0012). 작업자 프로세스에 보내므로
    pickle 할 수 있어야 한다.
    """

    def __call__(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        config: SelfPlayConfig,
        games: Iterable[tuple[int, PositionT | None]],
        *,
        parallel: int,
        device: torch.device | str = "cpu",
        cache: EvaluationCache | None = None,
        extras: SampleExtras = NO_EXTRAS,
    ) -> list[SelfPlayResult[PositionT, MoveT]]: ...


def play_self_play_episode(
    game: Game[PositionT, MoveT],
    network: Network,
    config: SelfPlayConfig,
    *,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    start: PositionT | None = None,
    extras: SampleExtras = NO_EXTRAS,
) -> SelfPlayResult[PositionT, MoveT]:
    """`start`(없으면 초기 국면)부터 종료까지 둔다.

    같은 시드, 같은 시작 국면, 같은 신경망은 같은 결과를 낸다. `exploration_moves` 는 `ply` 가
    아니라 이 대국에서 둔 수를 센다. `extras` 는 학습 샘플에 남길 것만 고르고 두는 수를 바꾸지
    않는다.
    """
    steps = _episode_steps(
        game, network, config, seed=seed, device=device, start=start, extras=extras
    )
    return run_alone(steps, network, device)


def play_self_play_episodes(
    game: Game[PositionT, MoveT],
    network: Network,
    config: SelfPlayConfig,
    games: Iterable[tuple[int, PositionT | None]],
    *,
    parallel: int,
    device: torch.device | str = "cpu",
    cache: EvaluationCache | None = None,
    extras: SampleExtras = NO_EXTRAS,
) -> list[SelfPlayResult[PositionT, MoveT]]:
    """`games` 의 `(시드, 시작 국면)` 마다 한 판씩, `parallel` 판까지 함께 두며 신경망 평가를
    묶는다. 결과는 `games` 의 순서다.

    대국마다는 `play_self_play_episode` 와 같다. 판을 따로따로 평가하는 신경망이면 `parallel` 에
    상관없이 같은 결과다. 실제 신경망은 묶는 크기에 따라 부동소수점 끝자리가 달라질 수 있다.
    `cache` 를 주면 같은 판의 평가를 되풀이하지 않는다. `games` 는 자리가 빌 때마다 하나씩 꺼낸다.
    """
    return run_batched(
        (
            _episode_steps(
                game, network, config, seed=seed, device=device, start=start, extras=extras
            )
            for seed, start in games
        ),
        network,
        width=parallel,
        device=device,
        cache=cache,
    )


def _episode_steps(
    game: Game[PositionT, MoveT],
    network: Network,
    config: SelfPlayConfig,
    *,
    seed: int | None,
    device: torch.device | str,
    start: PositionT | None,
    extras: SampleExtras,
) -> Steps[SelfPlayResult[PositionT, MoveT]]:
    """자가 대국 한 판을 평가마다 멈추는 작업으로 (`ai.batched`)."""
    search = config.search(game, network, seed=seed, device=device)
    rng = random.Random(seed)
    position = game.initial_position() if start is None else start
    moves: list[MoveT] = []
    turns: list[Turn[PositionT]] = []
    while (outcome := game.outcome(position)) is None:
        result = yield from search.search_steps(position)
        # `canonical` 은 후수 차례에서 비싸서 부르지 않는다. `encode` 는 원래 국면에 바로 부르고
        # 합법수는 인덱스를 옮겨 정규형으로 만든다.
        legal = canonical_action_indices(game, position, result.moves)
        # Gumbel 은 탐색이 정한 수를 두어 temperature 를 보지 않는다.
        temperature = 1.0 if len(moves) < config.exploration_moves else 0.0
        move = result.select_move(temperature, rng)
        turns.append(
            Turn(
                position,
                game.encode(position),
                SparsePolicy.over(legal, result.policy),
                result.search_value,
                result.surprise,
            )
        )
        moves.append(move)
        position = game.apply_move(position, move)
    return finished_episode(game, turns, tuple(moves), position, outcome, extras)


def finished_episode(
    game: Game[PositionT, MoveT],
    turns: Sequence[Turn[PositionT]],
    moves: tuple[MoveT, ...],
    final_position: PositionT,
    outcome: Outcome,
    extras: SampleExtras,
) -> SelfPlayResult[PositionT, MoveT]:
    """끝난 대국의 수마다의 기록에 나중에야 아는 것을 채운다."""
    # `replies[i]` 는 `turns[i + 1]` 의 정책 타깃을 `turns[i]` 의 프레임으로 옮긴 것이다.
    replies: list[SparsePolicy] = []
    if extras.opponent_policy:
        replies = [
            _seen_from(game, turn.position, following.position, following.policy)
            for turn, following in pairwise(turns)
        ]
    ahead = [_short_values(turns, outcome, horizon) for horizon in extras.short_value_horizons]
    samples = tuple(
        TrainingSample(
            turn.board,
            turn.policy,
            value_for(outcome, turn.position.player),
            opponent_policy=replies[number] if number < len(replies) else None,
            short_values=tuple(values[number] for values in ahead),
            search_value=turn.search_value if extras.search_value else None,
            surprise=turn.surprise if extras.surprise else None,
        )
        for number, turn in enumerate(turns)
    )
    return SelfPlayResult(Episode(moves, final_position, outcome), samples)


def _seen_from(
    game: Game[PositionT, MoveT],
    position: PositionT,
    following: PositionT,
    policy: SparsePolicy,
) -> SparsePolicy:
    """`following` 의 정규형 프레임에 있는 `policy` 를 `position` 의 정규형 프레임으로 옮긴다.
    확률이 0 인 행동은 뺀다."""
    nonzero = np.flatnonzero(policy.probabilities)
    moved = [
        game.to_canonical_action_index(position, game.from_canonical_action_index(following, index))
        for index in policy.indices[nonzero].tolist()
    ]
    return SparsePolicy(np.array(moved, dtype=np.int32), policy.probabilities[nonzero])


def _short_values(turns: Sequence[Turn[Any]], outcome: Outcome, horizon: float) -> list[float]:
    """수마다 짧은 시야의 가치: `(1-λ) Σ λ^k V(k수 뒤)`, 대국이 끝난 뒤의 몫은 최종 결과다.

    V 는 탐색 가치, λ 는 `1 - 1/horizon` 이고 값은 그 수를 둔 쪽 시점이다. 뒤에서부터
    `(1-λ) V + λ x 다음 값` 으로 구하면 같은 합이다.
    """
    decay = 1 - 1 / horizon
    values: list[float] = []
    value, player = value_for(outcome, Player.FIRST), Player.FIRST
    for turn in reversed(turns):
        mover = turn.position.player
        ahead = value if mover is player else -value
        value, player = (1 - decay) * turn.search_value + decay * ahead, mover
        values.append(value)
    return values[::-1]
