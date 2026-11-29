"""신경망이 이끄는 Gumbel 탐색 (Gumbel AlphaZero, ADR-0009).

mctx 의 `gumbel_muzero_policy` 와 같은 계산을 한다 (main 브랜치의 `qtransforms.py`·`policies.py`·
`action_selection.py`·`seq_halving.py`, 2026-11-29 에 읽음).

- 루트: Gumbel 노이즈 `g` 를 한 번 뽑고, Sequential Halving 일정(`considered_visits`)이 정한
  방문 수의 수 가운데 `g + logits + sigma(completed Q)` 가 가장 큰 수를 내려간다. 첫 단계에서
  방문 0 인 수를 고르는 것이 Gumbel-Top-k 의 비복원 추출이다.
- 내부: `softmax(logits + sigma(completed Q)) - N(a) / (1 + ΣN)` 이 가장 큰 수. 결정적이다.
- 둘 수: 가장 많이 방문한 수 가운데 `g + logits + sigma(completed Q)` 가 가장 큰 수.
- 정책 타깃: 개선된 정책 `softmax(logits + sigma(completed Q))`.

completed Q 는 방문하지 않은 수를 mixed value 로 채운 Q 이고, sigma 는 노드의 completed Q 를
min-max 로 [0, 1] 에 맞춰 `(c_visit + 최대 방문 수) x c_scale` 를 곱한 것이다. mctx 는 행동
공간 전체에서 min-max 하고 합법수가 아닌 행동은 방문하지 않은 수라 mixed value 를 받는다. 그래서
합법수가 행동 공간보다 적으면 mixed value 도 min-max 에 든다. 여기도 그렇게 한다. mctx 는 루트만
합법수를 가리고 내부 노드는 신경망의 로짓 그대로 보지만(MuZero), 여기는 내부에서도 합법수만 본다
(spec). 합법수가 아닌 행동의 mixed value 를 min-max 에 넣는 것은 루트와 같다.

Q 는 둔 쪽 시점의 `[-1, 1]` 가치다. 동점은 합법수 순서에서 앞선 수다. 트리와 `canonical` 을 다루는
방식은 `ai.mcts` 와 같다.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic

import numpy as np
import numpy.typing as npt
import torch

from ai.batched import Steps, run_alone
from ai.episode import value_for
from ai.mcts import SearchResult, canonical_action_indices
from ai.network import Network
from games.base import Game, MoveT, PositionT

# mctx `score_considered` 가 -inf 대신 쓰는 하한. 0 을 곱해도 NaN 이 되지 않는다.
_LOW_LOGIT = -1e9
# mctx `_rescale_qvalues` 의 분모 하한.
_RESCALE_EPSILON = 1e-8


@dataclass(frozen=True, slots=True)
class GumbelConfig:
    """Gumbel 고유 값. 값은 `scripts.shared.hyperparameters` 한 곳에 둔다."""

    # 루트에서 보는 후보 수의 상한 m. 실제 후보 수는 `min(m, 합법수)` 다.
    considered: int
    # sigma 의 배율 `(c_visit + 최대 방문 수) x c_scale`.
    c_visit: float
    c_scale: float
    # 루트의 Gumbel 노이즈 배율. 0 이면 노이즈가 없고 시드와 상관없이 결정적이다(평가).
    gumbel_scale: float

    def __post_init__(self) -> None:
        if self.considered < 1:
            raise ValueError(f"후보 수는 1 이상이다: {self.considered}")
        if self.c_visit < 0:
            raise ValueError(f"c_visit 은 0 이상이다: {self.c_visit}")
        if self.c_scale <= 0:
            raise ValueError(f"c_scale 은 0 보다 크다: {self.c_scale}")
        if self.gumbel_scale < 0:
            raise ValueError(f"Gumbel 배율은 0 이상이다: {self.gumbel_scale}")


def considered_visits(considered: int, simulations: int) -> tuple[int, ...]:
    """Sequential Halving 의 일정. `i` 번째 탐색은 루트의 방문 수가 `i` 번째 값인 수 중에서 고른다.

    mctx `get_sequence_of_considered_visits` 와 같다. 단계마다 남은 후보를
    `max(1, ⌊n / (⌈log2 m⌉ · 후보 수)⌋)` 번씩 방문하고, 후보 수를 `max(2, 후보 수 // 2)` 로 줄인다.
    """
    if considered <= 1:
        return tuple(range(simulations))
    log2max = math.ceil(math.log2(considered))
    sequence: list[int] = []
    visits = [0] * considered
    remaining = considered
    while len(sequence) < simulations:
        extra = max(1, int(simulations / (log2max * remaining)))
        for _ in range(extra):
            sequence.extend(visits[:remaining])
            for index in range(remaining):
                visits[index] += 1
        remaining = max(2, remaining // 2)
    return tuple(sequence[:simulations])


class _Node(Generic[PositionT, MoveT]):
    """트리의 한 국면. 처음 방문할 때 만들고 평가한다. 자식의 방문 수와 가치 합을 들고 있다."""

    __slots__ = (
        "child_value_sums",
        "child_visits",
        "children",
        "logits",
        "moves",
        "position",
        "priors",
        "raw_value",
        "terminal_value",
    )

    def __init__(self, position: PositionT) -> None:
        self.position = position
        # 끝난 국면이면 둘 차례인 쪽 시점의 결과. 진행 중이면 `None` 이다.
        self.terminal_value: float | None = None
        self.moves: tuple[MoveT, ...] = ()
        # 합법수의 로짓에서 가장 큰 것을 뺀 값과 그 softmax.
        self.logits: npt.NDArray[np.float64] = np.zeros(0)
        self.priors: npt.NDArray[np.float64] = np.zeros(0)
        # 신경망이 매긴 이 국면의 가치. 둘 차례인 쪽 시점이다.
        self.raw_value = 0.0
        self.children: list[_Node[PositionT, MoveT] | None] = []
        self.child_visits: npt.NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        # 자식 국면으로 가는 수를 **둔 쪽**(이 국면에서 둘 차례인 쪽) 시점의 가치 합.
        self.child_value_sums: npt.NDArray[np.float64] = np.zeros(0)


class GumbelSearch(Generic[PositionT, MoveT]):
    """한 게임과 한 신경망의 Gumbel 탐색. 탐색 사이에 트리를 남기지 않는다.

    `MCTS` 와 같은 모양이라 묶음 평가(`ai.batched`)와 작업자를 그대로 쓴다. 결과의 `chosen` 이 둘
    수이고 `policy` 는 개선된 정책이다.
    """

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        *,
        simulations: int,
        config: GumbelConfig,
        seed: int | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if simulations < 1:
            raise ValueError(f"탐색 횟수는 1 이상이다: {simulations}")
        self._game = game
        self._network = network
        self._simulations = simulations
        self._config = config
        self._rng = np.random.default_rng(seed)
        self._device = device
        # 행동 공간에 합법수가 아닌 행동이 있는지는 합법수 개수로 안다.
        self._actions = game.action_space_size

    def search(self, position: PositionT) -> SearchResult[MoveT]:
        """`position` 에서 탐색한다. 끝난 국면이거나 `canonical` 이 돌려준 국면이면 `ValueError`."""
        return run_alone(self.search_steps(position), self._network, self._device)

    def search_steps(self, position: PositionT) -> Steps[SearchResult[MoveT]]:
        """`search` 를 평가마다 멈추는 작업으로 (`ai.batched`). 신경망을 직접 부르지 않는다."""
        root: _Node[PositionT, MoveT] = _Node(position)
        yield from self._expand(root)
        if root.terminal_value is not None:
            raise ValueError("끝난 국면은 탐색할 수 없다")
        scale = self._config.gumbel_scale
        # 노이즈는 탐색마다 루트에서 한 번, 합법수 순서로 뽑는다.
        gumbel = (
            scale * self._rng.gumbel(size=len(root.moves)) if scale else np.zeros(len(root.moves))
        )
        schedule = considered_visits(
            min(self._config.considered, len(root.moves)), self._simulations
        )
        for considered in schedule:
            yield from self._simulate(root, gumbel, considered)
        return self._result(root, gumbel)

    def _simulate(
        self, root: _Node[PositionT, MoveT], gumbel: npt.NDArray[np.float64], considered: int
    ) -> Steps[None]:
        """루트에서 내려가 새 국면 하나(또는 끝난 국면)에 닿고 그 가치를 거슬러 올린다."""
        path: list[tuple[_Node[PositionT, MoveT], int]] = []
        node = root
        index = self._select_root(root, gumbel, considered)
        while True:
            path.append((node, index))
            child = node.children[index]
            if child is None:
                child = _Node(self._game.apply_move(node.position, node.moves[index]))
                node.children[index] = child
                value = yield from self._expand(child)
                break
            if child.terminal_value is not None:
                value = child.terminal_value
                break
            node = child
            index = self._select_interior(node)
        # `value` 는 닿은 국면에서 둘 차례인 쪽 시점이다. 그 국면으로 온 수를 둔 쪽은 상대다.
        for parent, chosen in reversed(path):
            value = -value
            parent.child_visits[chosen] += 1
            parent.child_value_sums[chosen] += value

    def _expand(self, node: _Node[PositionT, MoveT]) -> Steps[float]:
        """국면을 평가해 둘 차례인 쪽 시점의 가치를 돌려준다.

        끝난 국면은 신경망이 아니라 규칙으로 평가한다. 진행 중이면 합법수와 로짓을 채운다.
        """
        game = self._game
        outcome = game.outcome(node.position)
        if outcome is not None:
            node.terminal_value = value_for(outcome, node.position.player)
            return node.terminal_value

        node.moves = game.legal_moves(node.position)
        count = len(node.moves)
        node.children = [None] * count
        node.child_visits = np.zeros(count, dtype=np.int64)
        node.child_value_sums = np.zeros(count)
        logits, value = yield game.encode(node.position)
        indices = canonical_action_indices(game, node.position, node.moves)
        legal = logits[indices].astype(np.float64)
        node.logits = legal - legal.max()
        weights = np.exp(node.logits)
        node.priors = weights / weights.sum()
        node.raw_value = value
        return value

    def _sigma(self, node: _Node[PositionT, MoveT]) -> npt.NDArray[np.float64]:
        """sigma(completed Q). mctx `qtransform_completed_by_mix_value` 의 기본값과 같다."""
        visits = node.child_visits
        visited = visits > 0
        total = int(visits.sum())
        safe = np.where(visited, visits, 1)
        q = node.child_value_sums / safe
        # mixed value. 사전 확률 0 인 수도 NaN 이 나지 않게 아주 작은 값을 바닥으로 둔다.
        priors = np.maximum(np.finfo(np.float64).tiny, node.priors)
        visited_priors = float(priors[visited].sum())
        weighted = float((priors[visited] * q[visited]).sum() / visited_priors) if total else 0.0
        mixed = (node.raw_value + total * weighted) / (1 + total)
        completed = np.where(visited, q, mixed)
        low, high = float(completed.min()), float(completed.max())
        if len(node.moves) < self._actions:
            # 합법수가 아닌 행동은 방문하지 않은 수라 mixed value 를 받는다.
            low, high = min(low, mixed), max(high, mixed)
        normalized = (completed - low) / max(high - low, _RESCALE_EPSILON)
        return (self._config.c_visit + float(visits.max())) * self._config.c_scale * normalized

    def _select_root(
        self, root: _Node[PositionT, MoveT], gumbel: npt.NDArray[np.float64], considered: int
    ) -> int:
        """방문 수가 `considered` 인 수 가운데 `g + logits + sigma` 가 가장 큰 수의 번호."""
        return _best_considered(root, gumbel, self._sigma(root), considered)

    def _select_interior(self, node: _Node[PositionT, MoveT]) -> int:
        """개선된 정책에서 방문 비율을 뺀 값이 가장 큰 수의 번호."""
        improved = _softmax(node.logits + self._sigma(node))
        visits = node.child_visits
        return int(np.argmax(improved - visits / (1 + visits.sum())))

    def _result(
        self, root: _Node[PositionT, MoveT], gumbel: npt.NDArray[np.float64]
    ) -> SearchResult[MoveT]:
        sigma = self._sigma(root)
        chosen = _best_considered(root, gumbel, sigma, int(root.child_visits.max()))
        policy = np.zeros(self._game.action_space_size, dtype=np.float32)
        indices = canonical_action_indices(self._game, root.position, root.moves)
        policy[indices] = _softmax(root.logits + sigma)
        visits = tuple(int(count) for count in root.child_visits)
        return SearchResult(root.moves, visits, policy, chosen=root.moves[chosen])


def _best_considered(
    root: _Node[PositionT, MoveT],
    gumbel: npt.NDArray[np.float64],
    sigma: npt.NDArray[np.float64],
    considered: int,
) -> int:
    """mctx `score_considered` 의 argmax. 방문 수가 `considered` 가 아닌 수는 빠진다."""
    score = np.maximum(_LOW_LOGIT, gumbel + root.logits + sigma)
    score = np.where(root.child_visits == considered, score, -np.inf)
    return int(np.argmax(score))


def _softmax(logits: Sequence[float] | npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    values = np.asarray(logits, dtype=np.float64)
    weights = np.exp(values - values.max())
    return weights / weights.sum()
