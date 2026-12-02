"""신경망이 이끄는 몬테카를로 트리 탐색 (AlphaZero 의 PUCT).

트리는 받은 국면에서 수를 두어 만든 원래 국면들로만 이루어진다. `canonical` 은 후수 차례에서
경로 길이에 비례해 비싸서 부르지 않는다 — `encode` 는 원래 국면에 바로 부르고, 정책은 합법수의
행동 인덱스를 정규형 프레임으로 옮겨 읽는다. 전치표는 없다. `Position` 동등성은 경로를 포함하므로
판이 같은 두 국면도 반복 횟수가 다를 수 있다.

가치는 둘 차례인 쪽 시점이고 한 수를 거슬러 올라갈 때마다 부호가 뒤집힌다.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Generic, Protocol

import numpy as np
import numpy.typing as npt
import torch

from ai.base import PositionContraT
from ai.batched import Steps, run_alone
from ai.episode import value_for
from ai.network import Network
from games.base import Game, MoveT, PositionT

DEFAULT_C_PUCT = 1.25


def canonical_action_indices(
    game: Game[PositionT, MoveT], position: PositionT, moves: Sequence[MoveT]
) -> list[int]:
    """원래 국면 `position` 의 `moves` 를 정규형 프레임의 행동 인덱스로. 같은 순서다."""
    return [game.to_canonical_action_index(position, game.action_index(move)) for move in moves]


@dataclass(frozen=True, slots=True)
class RootNoise:
    """루트의 사전 확률에 섞는 Dirichlet 노이즈. 자가 대국에서만 켠다."""

    alpha: float
    epsilon: float = 0.25


@dataclass(frozen=True, eq=False)
class SearchResult(Generic[MoveT]):
    """탐색 한 번의 결과."""

    # 루트의 합법수와 각 수를 방문한 횟수. 같은 순서다.
    moves: tuple[MoveT, ...]
    visits: tuple[int, ...]
    # `(action_space_size,)` 정책 타깃 (`CONTEXT.md`). **정규형** 행동 인덱스이고 합이 1 이다.
    # PUCT 는 방문 분포, Gumbel 은 개선된 정책이다.
    policy: npt.NDArray[np.float32]
    # 탐색이 정한 둘 수. Gumbel 이 정하고, PUCT 는 `None` 이라 `select_move` 가 방문 수로 고른다.
    chosen: MoveT | None = None
    # 루트 Q: 루트의 평가와 탐색마다 거슬러 올린 가치의 평균. 둘 차례인 쪽 시점이고 -1 과 1
    # 사이다. 대국 화면의 형세가 쓴다. 정책 타깃과 두는 수에는 쓰지 않는다.
    value: float = field(kw_only=True)
    # 수마다의 Q(방문하지 않은 수는 mixed value)를 개선된 정책으로 평균한 값. 둘 차례인 쪽
    # 시점이다. 방문을 나눈 지는 수에 끌려 내려가지 않는다. Gumbel 만 계산한다.
    improved_value: float | None = field(default=None, kw_only=True)
    # 놀란 정도: 정책 타깃이 루트의 사전 확률과 다른 정도(KL). 0 이상이다. Gumbel 만 계산한다 —
    # PUCT 의 사전 확률에는 루트 노이즈가 섞일 수 있다.
    surprise: float | None = field(default=None, kw_only=True)
    # 수마다 탐색이 본 가치(Q). `moves` 와 같은 순서이고 둘 차례인 쪽 시점이다. 방문하지 않은 수는
    # `None` 이다. Gumbel 만 채운다 — 쓰는 곳(틀린 정도)이 Gumbel 자가 대국뿐이다.
    move_values: tuple[float | None, ...] = field(default=(), kw_only=True)

    @property
    def search_value(self) -> float:
        """탐색 가치 (`CONTEXT.md`): 학습 타깃이 쓰는 값. 개선된 정책이 없는 PUCT 는 루트 Q 다."""
        return self.value if self.improved_value is None else self.improved_value

    def select_move(self, temperature: float, rng: random.Random) -> MoveT:
        """탐색이 정한 수가 있으면 그 수다. 없으면 방문 수의 `1 / temperature` 제곱에 비례해 고른다.

        0 이면 가장 많이 방문한 수를 고르고, 여럿이면 그중에서 무작위다.
        """
        if temperature < 0:
            raise ValueError(f"temperature 는 0 이상이다: {temperature}")
        if self.chosen is not None:
            return self.chosen
        most = max(self.visits)
        if temperature == 0:
            weights = [float(count == most) for count in self.visits]
        else:
            # 가장 큰 값으로 먼저 나눠 낮은 temperature 에서도 넘치지 않게 한다.
            weights = [(count / most) ** (1 / temperature) for count in self.visits]
        return rng.choices(self.moves, weights=weights)[0]

    def sample_move(self, rng: random.Random) -> MoveT:
        """탐색이 정한 수가 있어도 방문 수에 비례해 고른다."""
        return rng.choices(self.moves, weights=self.visits)[0]


class Search(Protocol[PositionContraT, MoveT]):
    """탐색 방식 하나 (`CONTEXT.md`). `MCTS`(PUCT)와 `ai.gumbel.GumbelSearch` 가 있다."""

    def search(self, position: PositionContraT) -> SearchResult[MoveT]: ...

    def search_steps(self, position: PositionContraT) -> Steps[SearchResult[MoveT]]: ...


class _Node(Generic[PositionT, MoveT]):
    """트리의 한 국면. 처음 방문할 때 만들고 평가한다."""

    def __init__(self, position: PositionT) -> None:
        self.position = position
        self.visits = 0
        # 이 국면으로 오는 수를 **둔 쪽** 시점의 가치 합. 부모가 그대로 비교한다.
        self.value_sum = 0.0
        # 끝난 국면이면 둘 차례인 쪽 시점의 결과. 진행 중이면 `None` 이다.
        self.terminal_value: float | None = None
        self.moves: tuple[MoveT, ...] = ()
        self.priors: npt.NDArray[np.float64] = np.zeros(0)
        self.children: list[_Node[PositionT, MoveT] | None] = []


class MCTS(Generic[PositionT, MoveT]):
    """한 게임과 한 신경망의 탐색. 탐색 사이에 트리를 남기지 않는다."""

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        network: Network,
        *,
        simulations: int,
        c_puct: float = DEFAULT_C_PUCT,
        root_noise: RootNoise | None = None,
        seed: int | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if simulations < 1:
            raise ValueError(f"탐색 횟수는 1 이상이다: {simulations}")
        self._game = game
        self._network = network
        self._simulations = simulations
        self._c_puct = c_puct
        self._root_noise = root_noise
        self._rng = np.random.default_rng(seed)
        self._device = device

    def search(self, position: PositionT) -> SearchResult[MoveT]:
        """`position` 에서 탐색한다. 끝난 국면이거나 `canonical` 이 돌려준 국면이면 `ValueError`."""
        return run_alone(self.search_steps(position), self._network, self._device)

    def search_steps(self, position: PositionT) -> Steps[SearchResult[MoveT]]:
        """`search` 를 평가마다 멈추는 작업으로 (`ai.batched`). 신경망을 직접 부르지 않는다."""
        root, root_value = yield from self._start(position)
        for _ in range(self._simulations):
            yield from self._simulate(root)
        return self._result(root, root_value)

    def search_progress(self, position: PositionT, every: int) -> Iterator[SearchResult[MoveT]]:
        """`search` 와 같은 탐색을 하며 `every` 번마다 그때까지의 결과를 낸다. 트리 하나를 키우고,
        마지막 것은 `search` 의 결과와 같다. 대국 화면이 추천수를 다듬어 가며 보이는 데 쓴다 —
        그만 받으면 탐색도 거기서 멈춘다."""
        if every < 1:
            raise ValueError(f"결과를 내는 간격은 1 이상이다: {every}")
        root, root_value = run_alone(self._start(position), self._network, self._device)
        for done in range(1, self._simulations + 1):
            run_alone(self._simulate(root), self._network, self._device)
            if done % every == 0 or done == self._simulations:
                yield self._result(root, root_value)

    def _start(self, position: PositionT) -> Steps[tuple[_Node[PositionT, MoveT], float]]:
        """루트를 펼치고 (루트, 루트의 평가)를 돌려준다. 끝난 국면이면 `ValueError`."""
        root: _Node[PositionT, MoveT] = _Node(position)
        root_value = yield from self._expand(root)
        if root.terminal_value is not None:
            raise ValueError("끝난 국면은 탐색할 수 없다")
        # 루트를 평가한 것도 방문이다. 0 이면 첫 선택이 사전 확률을 보지 못한다.
        root.visits = 1
        if self._root_noise is not None:
            self._add_noise(root, self._root_noise)
        return root, root_value

    def _simulate(self, root: _Node[PositionT, MoveT]) -> Steps[None]:
        """루트에서 PUCT 로 내려가 새 국면 하나(또는 끝난 국면)에 닿고 그 가치를 거슬러 올린다."""
        path = [root]
        node = root
        while node.terminal_value is None:
            index = self._select(node)
            child = node.children[index]
            if child is None:
                child = _Node(self._game.apply_move(node.position, node.moves[index]))
                node.children[index] = child
                value = yield from self._expand(child)
                path.append(child)
                break
            node = child
            path.append(node)
        else:
            value = node.terminal_value
        self._backup(path, value)

    def _expand(self, node: _Node[PositionT, MoveT]) -> Steps[float]:
        """국면을 평가해 둘 차례인 쪽 시점의 가치를 돌려준다.

        끝난 국면은 신경망이 아니라 규칙으로 평가한다. 진행 중이면 합법수와 사전 확률을 채운다.
        """
        game = self._game
        outcome = game.outcome(node.position)
        if outcome is not None:
            node.terminal_value = value_for(outcome, node.position.player)
            return node.terminal_value

        node.moves = game.legal_moves(node.position)
        node.children = [None] * len(node.moves)
        logits, value = yield game.encode(node.position)
        indices = canonical_action_indices(game, node.position, node.moves)
        legal = logits[indices].astype(np.float64)
        # 합법수만의 softmax. 가장 큰 로짓을 빼 넘치지 않게 한다.
        weights = np.exp(legal - legal.max())
        node.priors = weights / weights.sum()
        return value

    def _add_noise(self, root: _Node[PositionT, MoveT], noise: RootNoise) -> None:
        sample = self._rng.dirichlet([noise.alpha] * len(root.moves))
        root.priors = (1 - noise.epsilon) * root.priors + noise.epsilon * sample

    def _select(self, node: _Node[PositionT, MoveT]) -> int:
        """PUCT 점수가 가장 큰 수의 번호. 방문하지 않은 수의 가치는 0 으로 본다."""
        exploration = self._c_puct * math.sqrt(node.visits)

        def score(index: int) -> float:
            child = node.children[index]
            visits = 0 if child is None else child.visits
            value = 0.0 if child is None else child.value_sum / child.visits
            return value + exploration * node.priors[index] / (1 + visits)

        return max(range(len(node.moves)), key=score)

    def _backup(self, path: list[_Node[PositionT, MoveT]], value: float) -> None:
        """`value` 는 `path` 마지막 국면에서 둘 차례인 쪽 시점이다."""
        for node in reversed(path):
            # 이 국면으로 오는 수를 둔 쪽은 여기서 둘 차례인 쪽의 상대다.
            value = -value
            node.value_sum += value
            node.visits += 1

    def _result(self, root: _Node[PositionT, MoveT], root_value: float) -> SearchResult[MoveT]:
        visits = tuple(0 if child is None else child.visits for child in root.children)
        policy = np.zeros(self._game.action_space_size, dtype=np.float32)
        indices = canonical_action_indices(self._game, root.position, root.moves)
        policy[indices] = np.asarray(visits, dtype=np.float32) / sum(visits)
        # 루트의 `value_sum` 은 루트로 오는 수를 둔 쪽(상대) 시점이고 루트 평가를 담지 않는다.
        value = (root_value - root.value_sum) / root.visits
        return SearchResult(root.moves, visits, policy, value=value)


class MCTSAI(Generic[PositionT, MoveT]):
    """탐색해 수를 고르는 AI (`CONTEXT.md`). 탐색이 정한 수가 없으면(PUCT) 방문 수로 고른다."""

    def __init__(
        self,
        mcts: Search[PositionT, MoveT],
        *,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self._mcts = mcts
        self._temperature = temperature
        self._rng = random.Random(seed)

    def choose(self, position: PositionT) -> MoveT:
        return self._mcts.search(position).select_move(self._temperature, self._rng)


class RunnerUpAI(Generic[PositionT, MoveT]):
    """가장 많이 방문한 수 대신 가끔 그다음 수를 두는, 일부러 약하게 한 AI.

    `probability` 의 확률로 방문 수 2위부터 `1 + runner_ups` 위까지의 수 중 하나를 방문 수에
    비례해 고른다. 방문 비율이 `min_share` 보다 적은 수는 빼고, 남는 수가 없으면 1위 수를 둔다.
    탐색이 진지하게 본 수 중에서만 놓치므로 무작위 수를 섞는 것보다 그럴듯하게 진다.

    `search` 는 국면의 탐색 결과다. 같은 국면을 여러 번 물으면 기억해 두는 쪽이 빠르다.
    """

    def __init__(
        self,
        search: Callable[[PositionT], SearchResult[MoveT]],
        probability: float,
        *,
        runner_ups: int = 2,
        min_share: float = 0.1,
        seed: int | None = None,
    ) -> None:
        if not 0 <= probability <= 1:
            raise ValueError(f"확률은 0 과 1 사이다: {probability}")
        self._search = search
        self._probability = probability
        self._runner_ups = runner_ups
        self._min_share = min_share
        self._rng = random.Random(seed)

    def choose(self, position: PositionT) -> MoveT:
        result = self._search(position)
        total = sum(result.visits)
        ranked = sorted(zip(result.visits, result.moves, strict=True), key=lambda pair: -pair[0])
        others = [
            (visits, move)
            for visits, move in ranked[1 : 1 + self._runner_ups]
            if visits >= self._min_share * total
        ]
        if others and self._rng.random() < self._probability:
            return self._rng.choices(
                [move for _, move in others], weights=[visits for visits, _ in others]
            )[0]
        return ranked[0][1]
