"""자가 대국. 한 AI 가 자기 자신과 한 판을 두고 학습 샘플을 남긴다 (`CONTEXT.md`).

정책 타깃을 남겨야 해서 `play_episode` 를 쓰지 않고 자기 loop 를 둔다. 거울 증강은 하지 않는다
(ADR-0005).
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Generic

import numpy as np
import numpy.typing as npt
import torch

from ai.batched import EvaluationCache, Steps, run_alone, run_batched
from ai.episode import Episode, value_for
from ai.gumbel import GumbelConfig, GumbelSearch
from ai.mcts import (
    DEFAULT_C_PUCT,
    MCTS,
    RootNoise,
    Search,
    SearchResult,
    canonical_action_indices,
)
from ai.network import Network
from games.base import Game, MoveT, Outcome, Player, PositionT


@dataclass(frozen=True, slots=True)
class SelfPlayConfig:
    """자가 대국의 설정. 값은 게임마다 다르고 합성 루트가 고른다.

    탐색 방식은 `gumbel` 이 있으면 Gumbel, 없으면 PUCT 다. PUCT 는 루트 노이즈를 늘 켜고 첫
    `exploration_moves` 수를 temperature 1 로 고른다. Gumbel 은 탐험을 Gumbel 노이즈가 맡아
    루트 노이즈와 temperature 수를 갖지 않는다 (ADR-0009). 어긋나면 만들 때 `ValueError` 다.

    M10~M12 는 켜고 끄는 학습 방법이고(`.scratch/training-methods`) Gumbel 에만 쓴다. 자가 대국만
    바꾸고 평가 대국은 바꾸지 않는다.
    """

    simulations: int
    root_noise: RootNoise | None = None
    # 대국의 첫 몇 수(양쪽을 합쳐 센다)를 temperature 1 로 고른다. 그 뒤는 0 이다.
    exploration_moves: int = 0
    c_puct: float = DEFAULT_C_PUCT
    gumbel: GumbelConfig | None = None
    # M10: 탐색 횟수를 처음 값에서 끝 값까지 몇 세대에 걸쳐 늘리는지. 0 이면 끈다. 켜면
    # 학습 루프가 세대마다 `simulations` 를 `simulations_at` 의 값으로 바꿔 둔다.
    simulations_generations: int = 0
    simulations_start: int = 16
    simulations_end: int = 64
    # M11: 대국의 첫 몇 수(양쪽을 합쳐 센다)를 방문 수에 비례해 고른다. 0 이면 끈다. Gumbel 에
    # temperature 수가 없다는 규칙의 예외다 (ADR-0009).
    gumbel_exploration_moves: int = 0
    # M12: 크게 탐색하는 수의 비율. 1 이면 끈다. 켜면 `simulations` 대신 아래의 둘을 쓰고, 크게
    # 탐색한 수만 학습 샘플로 남긴다.
    full_search_fraction: float = 1.0
    full_simulations: int = 100
    # 작은 탐색은 Gumbel 노이즈 없이 한다.
    fast_simulations: int = 20

    def __post_init__(self) -> None:
        self._check_methods()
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

    def _check_methods(self) -> None:
        """M10~M12 의 값을 확인한다."""
        for name in ("simulations_generations", "gumbel_exploration_moves"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 는 0 이상이다: {getattr(self, name)}")
        if not 1 <= self.simulations_start <= self.simulations_end:
            raise ValueError(
                "simulations_start 는 1 이상이고 simulations_end 를 넘지 않는다: "
                f"{self.simulations_start}, {self.simulations_end}"
            )
        if not 0 < self.full_search_fraction <= 1:
            raise ValueError(
                f"full_search_fraction 은 0 보다 크고 1 이하다: {self.full_search_fraction}"
            )
        if not 1 <= self.fast_simulations <= self.full_simulations:
            raise ValueError(
                "fast_simulations 는 1 이상이고 full_simulations 를 넘지 않는다: "
                f"{self.fast_simulations}, {self.full_simulations}"
            )
        if self.splits_searches and self.simulations_generations:
            raise ValueError("탐색 횟수 늘려 가기와 탐색 크기 나누기는 함께 켤 수 없다")
        if self.gumbel is None and (
            self.simulations_generations or self.gumbel_exploration_moves or self.splits_searches
        ):
            raise ValueError(
                "simulations_generations, gumbel_exploration_moves, full_search_fraction 은 "
                "Gumbel 자가 대국에만 쓴다"
            )

    @property
    def splits_searches(self) -> bool:
        """M12 를 켰는지."""
        return self.full_search_fraction < 1

    @property
    def method(self) -> str:
        """탐색 방식의 이름. `"puct"` 또는 `"gumbel"`."""
        return "puct" if self.gumbel is None else "gumbel"

    def simulations_at(self, generation: int) -> int:
        """`generation` 세대(1 부터)의 탐색 횟수. 세대 번호로만 정한다.

        M10 을 켜면 1세대는 `simulations_start`, `1 + simulations_generations` 세대부터는
        `simulations_end` 이고 그 사이는 직선을 반올림한 값이다. 끄면 `simulations` 다.
        """
        if not self.simulations_generations:
            return self.simulations
        progress = min(1.0, (generation - 1) / self.simulations_generations)
        return round(
            self.simulations_start + (self.simulations_end - self.simulations_start) * progress
        )

    def search(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        *,
        seed: int | None,
        device: torch.device | str,
    ) -> Search[PositionT, MoveT]:
        """이 설정의 탐색. 대국 하나에 하나씩 만든다. M12 를 켜면 큰 탐색이다."""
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
            simulations=self.full_simulations if self.splits_searches else self.simulations,
            config=self.gumbel,
            seed=seed,
            device=device,
        )

    def fast_search(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        *,
        device: torch.device | str,
    ) -> Search[PositionT, MoveT] | None:
        """M12 의 작은 탐색. 노이즈가 없어 시드를 받지 않는다. M12 를 끄면 `None` 이다."""
        if not self.splits_searches:
            return None
        assert self.gumbel is not None
        return GumbelSearch(
            game,
            network,
            simulations=self.fast_simulations,
            config=replace(self.gumbel, gumbel_scale=0.0),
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
    """확률이 0 이 아닌 행동만 담은 행동 분포. 행동 공간 전체를 담으면 버퍼가 1GB 넘게 커진다."""

    indices: npt.NDArray[np.int32]
    # `indices` 와 같은 순서다.
    probabilities: npt.NDArray[np.float32]


@dataclass(frozen=True, eq=False)
class TrainingSample:
    """한 수에서 남기는 학습 데이터. 모두 그 국면의 **정규형** 프레임이다."""

    # `(C, H, W)` 정규형 입력.
    board: npt.NDArray[np.float32]
    # `(action_space_size,)` 합법수 마스크.
    legal_mask: npt.NDArray[np.bool_]
    # `(action_space_size,)` 탐색이 낸 정책 타깃. PUCT 는 루트 노이즈의 영향이 든 방문 분포다.
    policy: npt.NDArray[np.float32]
    # 그 국면에서 둘 차례인 쪽 시점의 최종 결과. 승 +1, 무 0, 패 -1.
    value: float
    # 대국의 몇 번째 수를 둔 국면인지. `Episode.moves` 의 자리이고 0 부터 센다.
    move_number: int
    # 아래는 `SampleExtras` 가 고른 것만 채운다.
    # 다음 수의 정책 타깃을 **이** 국면의 정규형 프레임으로 옮긴 것. 마지막 수이거나
    # 다음 수가 작은 탐색(M12)이면 없다.
    opponent_policy: SparsePolicy | None = None
    # 시야마다 짧은 시야의 가치. 둘 차례인 쪽 시점이다.
    short_values: tuple[float, ...] = ()
    # 탐색 가치 (`SearchResult.search_value`). 둘 차례인 쪽 시점이다.
    search_value: float | None = None
    # 놀란 정도 (`SearchResult.surprise`).
    surprise: float | None = None


@dataclass(frozen=True, eq=False)
class SelfPlayResult(Generic[PositionT, MoveT]):
    """자가 대국 한 판.

    학습 샘플은 둔 순서이고, 몇 번째 수의 것인지는 `TrainingSample.move_number` 다. M12 를 켜면
    크게 탐색한 수만 남아 수보다 적거나 하나도 없을 수 있다.
    """

    episode: Episode[PositionT, MoveT]
    samples: tuple[TrainingSample, ...]
    # 이 대국에서 한 탐색 횟수의 합.
    simulations: int
    # 수마다 그 국면의 틀린 정도 (`CONTEXT.md`). `episode.moves` 와 같은 순서다. PUCT 는 비어 있다.
    regrets: tuple[float, ...]


@dataclass(frozen=True, eq=False)
class _PartialSample:
    """나중에야 아는 것(가치 타깃, 다음 수의 정책 타깃)이 빠진 학습 샘플."""

    board: npt.NDArray[np.float32]
    legal_mask: npt.NDArray[np.bool_]
    policy: npt.NDArray[np.float32]
    surprise: float | None


@dataclass(frozen=True, eq=False)
class _Turn:
    """대국의 한 수. 값은 모두 둔 쪽 시점이다."""

    player: Player
    search_value: float
    # 둔 수의 Q. Gumbel 에만 있다.
    move_value: float | None
    # 작은 탐색(M12)으로 둔 수는 학습 샘플을 남기지 않아 `None` 이다.
    kept: _PartialSample | None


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

    같은 시드, 같은 시작 국면, 같은 신경망은 같은 결과를 낸다. `exploration_moves` 와
    `gumbel_exploration_moves` 는 `ply` 가 아니라 이 대국에서 둔 수를 센다. `extras` 는 학습
    샘플에 남길 것만 고르고 두는 수를 바꾸지 않는다.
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
    full = config.search(game, network, seed=seed, device=device)
    fast = config.fast_search(game, network, device=device)
    rng = random.Random(seed)
    # M11 을 켜고 꺼도 같은 수가 크게 탐색되도록, 수를 고르는 난수와 나눈다.
    size_rng = random.Random(None if seed is None else f"{seed}:search-size")
    position = game.initial_position() if start is None else start
    moves: list[MoveT] = []
    turns: list[_Turn] = []
    simulations = 0
    # `replies[i]` 는 `turns[i + 1]` 의 정책 타깃을 `turns[i]` 의 프레임으로 옮긴 것이다. 둘 중
    # 하나라도 작은 탐색이면 `None` 이다.
    replies: list[SparsePolicy | None] = []
    previous: PositionT | None = None
    while (outcome := game.outcome(position)) is None:
        search = full
        if fast is not None and size_rng.random() >= config.full_search_fraction:
            search = fast
        is_full = search is full
        result = yield from search.search_steps(position)
        simulations += sum(result.visits)
        if extras.opponent_policy and previous is not None:
            learned = is_full and turns[-1].kept is not None
            replies.append(_seen_from(game, previous, position, result.policy) if learned else None)
        if len(moves) < config.gumbel_exploration_moves:
            move = result.sample_move(rng)
        else:
            # Gumbel 은 탐색이 정한 수를 두어 temperature 를 보지 않는다.
            temperature = 1.0 if len(moves) < config.exploration_moves else 0.0
            move = result.select_move(temperature, rng)
        turns.append(
            _Turn(
                position.player,
                result.search_value,
                result.move_values[result.moves.index(move)] if result.move_values else None,
                _partial_sample(game, position, result) if is_full else None,
            )
        )
        moves.append(move)
        previous = position
        position = game.apply_move(position, move)

    ahead = [_short_values(turns, outcome, horizon) for horizon in extras.short_value_horizons]
    samples = tuple(
        TrainingSample(
            turn.kept.board,
            turn.kept.legal_mask,
            turn.kept.policy,
            value_for(outcome, turn.player),
            number,
            opponent_policy=replies[number] if number < len(replies) else None,
            short_values=tuple(values[number] for values in ahead),
            search_value=turn.search_value if extras.search_value else None,
            surprise=turn.kept.surprise if extras.surprise else None,
        )
        for number, turn in enumerate(turns)
        if turn.kept is not None
    )
    return SelfPlayResult(
        Episode(tuple(moves), position, outcome), samples, simulations, _regrets(turns, outcome)
    )


def _partial_sample(
    game: Game[PositionT, MoveT], position: PositionT, result: SearchResult[MoveT]
) -> _PartialSample:
    # `canonical` 은 후수 차례에서 비싸서 부르지 않는다. `encode` 는 원래 국면에 바로 부르고
    # 마스크는 합법수의 인덱스를 옮겨 만든다.
    legal_mask = np.zeros(game.action_space_size, dtype=bool)
    legal_mask[canonical_action_indices(game, position, result.moves)] = True
    return _PartialSample(game.encode(position), legal_mask, result.policy, result.surprise)


def _seen_from(
    game: Game[PositionT, MoveT],
    position: PositionT,
    following: PositionT,
    policy: npt.NDArray[np.float32],
) -> SparsePolicy:
    """`following` 의 정규형 프레임에 있는 `policy` 를 `position` 의 정규형 프레임으로 옮긴다."""
    nonzero = np.flatnonzero(policy)
    moved = [
        game.to_canonical_action_index(
            position, game.from_canonical_action_index(following, int(index))
        )
        for index in nonzero
    ]
    return SparsePolicy(np.array(moved, dtype=np.int32), policy[nonzero])


def _short_values(turns: Sequence[_Turn], outcome: Outcome, horizon: float) -> list[float]:
    """수마다 짧은 시야의 가치: `(1-λ) Σ λ^k V(k수 뒤)`, 대국이 끝난 뒤의 몫은 최종 결과다.

    V 는 탐색 가치, λ 는 `1 - 1/horizon` 이고 값은 그 수를 둔 쪽 시점이다. 뒤에서부터
    `(1-λ) V + λ x 다음 값` 으로 구하면 같은 합이다.
    """
    decay = 1 - 1 / horizon
    values: list[float] = []
    value, player = value_for(outcome, Player.FIRST), Player.FIRST
    for turn in reversed(turns):
        ahead = value if turn.player is player else -value
        value, player = (1 - decay) * turn.search_value + decay * ahead, turn.player
        values.append(value)
    return values[::-1]


def _regrets(turns: Sequence[_Turn], outcome: Outcome) -> tuple[float, ...]:
    """수마다 그 국면의 틀린 정도: 그 수부터 끝까지 `(둔 수의 Q - 최종 결과)²` 의 평균.

    두 값은 그 수를 둔 쪽 시점이다. Q 가 없는 탐색(PUCT)이면 비어 있다.
    """
    regrets: list[float] = []
    total = 0.0
    for turn in reversed(turns):
        if turn.move_value is None:
            return ()
        total += (turn.move_value - value_for(outcome, turn.player)) ** 2
        regrets.append(total / (len(regrets) + 1))
    return tuple(reversed(regrets))
