"""Gumbel 탐색의 선택 계산을 가볍게 한 구현이 단순한 기준 구현과 같은 답을 내는지 (ADR-0008).

기준 구현은 이 파일에 둔다. 가볍게 하기 전의 `ai.gumbel.GumbelSearch` 그대로이고, 노드의 자식 통계를
numpy 배열로 들고 선택마다 completed Q·정규화·softmax 를 배열 연산으로 다시 계산한다. 빠른 구현은
방문 수, 정책 타깃(비트까지), 둘 수가 이것과 같아야 한다.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Generic

import numpy as np
import numpy.typing as npt
import pytest
import torch

from ai.batched import Steps, run_alone
from ai.episode import value_for
from ai.gumbel import GumbelConfig, GumbelSearch, considered_visits, numpy_sum
from ai.mcts import SearchResult, canonical_action_indices
from ai.network import Network
from ai.resnet import ResNet, ResNetConfig
from games.base import Game, MoveT, PositionT
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import EVALUATION_GUMBEL, GUMBEL
from tests.stub_networks import PerBoardModule

_LOW_LOGIT = -1e9
_RESCALE_EPSILON = 1e-8


class _ReferenceNode(Generic[PositionT, MoveT]):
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
        self.children: list[_ReferenceNode[PositionT, MoveT] | None] = []
        self.child_visits: npt.NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        # 자식 국면으로 가는 수를 **둔 쪽**(이 국면에서 둘 차례인 쪽) 시점의 가치 합.
        self.child_value_sums: npt.NDArray[np.float64] = np.zeros(0)


class ReferenceGumbelSearch(Generic[PositionT, MoveT]):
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
        root: _ReferenceNode[PositionT, MoveT] = _ReferenceNode(position)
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
        self,
        root: _ReferenceNode[PositionT, MoveT],
        gumbel: npt.NDArray[np.float64],
        considered: int,
    ) -> Steps[None]:
        """루트에서 내려가 새 국면 하나(또는 끝난 국면)에 닿고 그 가치를 거슬러 올린다."""
        path: list[tuple[_ReferenceNode[PositionT, MoveT], int]] = []
        node = root
        index = self._select_root(root, gumbel, considered)
        while True:
            path.append((node, index))
            child = node.children[index]
            if child is None:
                child = _ReferenceNode(self._game.apply_move(node.position, node.moves[index]))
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

    def _expand(self, node: _ReferenceNode[PositionT, MoveT]) -> Steps[float]:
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

    def _sigma(self, node: _ReferenceNode[PositionT, MoveT]) -> npt.NDArray[np.float64]:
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
        self,
        root: _ReferenceNode[PositionT, MoveT],
        gumbel: npt.NDArray[np.float64],
        considered: int,
    ) -> int:
        """방문 수가 `considered` 인 수 가운데 `g + logits + sigma` 가 가장 큰 수의 번호."""
        return _reference_best_considered(root, gumbel, self._sigma(root), considered)

    def _select_interior(self, node: _ReferenceNode[PositionT, MoveT]) -> int:
        """개선된 정책에서 방문 비율을 뺀 값이 가장 큰 수의 번호."""
        improved = _reference_softmax(node.logits + self._sigma(node))
        visits = node.child_visits
        return int(np.argmax(improved - visits / (1 + visits.sum())))

    def _result(
        self, root: _ReferenceNode[PositionT, MoveT], gumbel: npt.NDArray[np.float64]
    ) -> SearchResult[MoveT]:
        sigma = self._sigma(root)
        chosen = _reference_best_considered(root, gumbel, sigma, int(root.child_visits.max()))
        policy = np.zeros(self._game.action_space_size, dtype=np.float32)
        indices = canonical_action_indices(self._game, root.position, root.moves)
        policy[indices] = _reference_softmax(root.logits + sigma)
        visits = tuple(int(count) for count in root.child_visits)
        # 루트 Q 는 이 기준 구현 뒤에 더해 비교하지 않는다.
        return SearchResult(root.moves, visits, policy, chosen=root.moves[chosen], value=0.0)


def _reference_best_considered(
    root: _ReferenceNode[PositionT, MoveT],
    gumbel: npt.NDArray[np.float64],
    sigma: npt.NDArray[np.float64],
    considered: int,
) -> int:
    """mctx `score_considered` 의 argmax. 방문 수가 `considered` 가 아닌 수는 빠진다."""
    score = np.maximum(_LOW_LOGIT, gumbel + root.logits + sigma)
    score = np.where(root.child_visits == considered, score, -np.inf)
    return int(np.argmax(score))


def _reference_softmax(
    logits: Sequence[float] | npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    values = np.asarray(logits, dtype=np.float64)
    weights = np.exp(values - values.max())
    return weights / weights.sum()


# --- 같은 답인지 -------------------------------------------------------------------------------


def _games() -> dict[str, Game[Any, Any]]:
    from scripts.shared.setups import SETUPS

    return {
        "tictactoe": TicTacToe(),
        "nano": SETUPS["nano-gungi"].game,
        "mini": SETUPS["mini-gungi"].game,
    }


def _positions(game: Game[Any, Any], count: int, seed: int) -> list[Any]:
    """처음 국면에서 무작위로 둔 대국들의 끝나지 않은 국면.

    둔 수의 홀짝을 번갈아 후수 차례를 섞는다.
    """
    rng = random.Random(seed)
    found: list[Any] = []
    while len(found) < count:
        position = game.initial_position()
        for _ in range(2 * rng.randrange(6) + len(found) % 2):
            if game.outcome(position) is not None:
                break
            position = game.apply_move(position, rng.choice(game.legal_moves(position)))
        if game.outcome(position) is None:
            found.append(position)
    return found


def _network(game: Game[Any, Any], kind: str) -> Network:
    if kind == "per-board":
        return PerBoardModule(game.action_space_size).eval()
    torch.manual_seed(0)
    network = ResNet(game.tensor_shape, game.action_space_size, ResNetConfig(2, 16)).eval()
    # 학습하지 않은 신경망은 로짓이 고르다. 크게 키워 사전 확률과 가치가 갈리게 한다.
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.mul_(3.0)
    return network


def assert_same_search(
    game: Game[Any, Any],
    network: Network,
    position: Any,
    simulations: int,
    config: GumbelConfig,
    seed: int,
) -> None:
    fast = GumbelSearch(game, network, simulations=simulations, config=config, seed=seed)
    reference = ReferenceGumbelSearch(
        game, network, simulations=simulations, config=config, seed=seed
    )
    with torch.no_grad():
        got, expected = fast.search(position), reference.search(position)
    assert got.moves == expected.moves
    assert got.visits == expected.visits
    assert got.chosen == expected.chosen
    assert got.policy.dtype == expected.policy.dtype
    assert got.policy.tobytes() == expected.policy.tobytes()


@pytest.mark.parametrize("name", ["tictactoe", "nano", "mini"])
@pytest.mark.parametrize("kind", ["per-board", "resnet"])
@pytest.mark.parametrize("simulations", [1, 3, 4, 16, 100])
def test_random_positions_match_the_reference(name: str, kind: str, simulations: int) -> None:
    game = _games()[name]
    network = _network(game, kind)
    count = 4 if simulations == 100 else 8
    positions = _positions(game, count, seed=simulations)
    # 후수 차례(정규형이 판을 뒤집는다)와 합법수가 후보 수 m 보다 적은 국면이 들어 있다.
    assert any(position.player != game.initial_position().player for position in positions)
    assert any(len(game.legal_moves(position)) < GUMBEL.considered for position in positions)
    for index, position in enumerate(positions):
        assert_same_search(game, network, position, simulations, GUMBEL, seed=index)
        assert_same_search(game, network, position, simulations, EVALUATION_GUMBEL, seed=index)


def test_a_search_reused_across_positions_matches_the_reference() -> None:
    # 한 탐색 객체가 난수를 이어 쓰는 자가 대국처럼, 여러 국면을 차례로 탐색한다.
    game = _games()["nano"]
    network = _network(game, "resnet")
    fast = GumbelSearch(game, network, simulations=32, config=GUMBEL, seed=7)
    reference = ReferenceGumbelSearch(game, network, simulations=32, config=GUMBEL, seed=7)
    with torch.no_grad():
        for position in _positions(game, 20, seed=3):
            got, expected = fast.search(position), reference.search(position)
            assert (got.visits, got.chosen) == (expected.visits, expected.chosen)
            assert got.policy.tobytes() == expected.policy.tobytes()


# --- numpy 의 합 순서 ---------------------------------------------------------------------------


def _bits(value: float) -> bytes:
    return np.float64(value).tobytes()


@pytest.mark.parametrize("seed", range(5))
def test_numpy_sum_adds_in_the_order_numpy_does(seed: int) -> None:
    rng = random.Random(seed)
    for length in [*range(0, 40), 63, 64, 65, 127, 128, 129, 200, 300]:
        values = [rng.uniform(-1, 1) * 10 ** rng.randint(-8, 3) for _ in range(length)]
        assert _bits(numpy_sum(values)) == _bits(float(np.asarray(values).sum())), length


def test_numpy_sum_keeps_the_sign_of_zero() -> None:
    for values in ([], [0.0], [-0.0], [-0.0, -0.0], [-0.0] * 9, [0.0, -0.0]):
        assert _bits(numpy_sum(values)) == _bits(float(np.asarray(values, dtype=np.float64).sum()))
