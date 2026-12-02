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

선택 계산은 자식 몇 개짜리 리스트를 순수 Python 으로 돈다. 노드를 지날 때마다 하는 계산이라 numpy 의
호출 비용이 계산보다 컸다 (`docs/speedup.md` 의 "4단계 뒤" 절). 결과는 numpy 배열로 계산하던
구현과 비트까지 같다. 신경망의 출력이 유한할 때이고, NaN 은 `max` 와 `np.maximum` 이 다르게
다룬다. `tests/test_gumbel_cost.py` 가 그 구현을 기준으로 남겨 비교한다 (ADR-0008). 그래서 합은
numpy 의 순서로 더하고(`numpy_sum`), `exp` 는 numpy 로 한다 — CPU 에 따라 `math.exp` 와 끝자리가
다를 수 있다 [추정, 이 컴퓨터(AVX-512 없음)에서는 같았다].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic

import numpy as np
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
# mixed value 의 가중치(사전 확률)의 바닥. 사전 확률 0 인 수도 NaN 이 나지 않게 한다.
_TINY = float(np.finfo(np.float64).tiny)
# numpy 의 pairwise 합이 한 덩어리로 더하는 크기 (`PW_BLOCKSIZE`)와 그 안의 누적기 수.
_PAIRWISE_BLOCK = 128
_PAIRWISE_LANES = 8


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
    """트리의 한 국면. 처음 방문할 때 만들고 평가한다. 자식의 방문 수와 가치 합을 들고 있다.

    자식마다의 값은 합법수 순서의 리스트다.
    """

    __slots__ = (
        "child_value_sums",
        "child_visits",
        "children",
        "floored_priors",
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
        self.logits: list[float] = []
        self.priors: list[float] = []
        # mixed value 의 가중치: 바닥(`_TINY`)을 깐 사전 확률. Gumbel 은 펼친 뒤 사전 확률을 바꾸지
        # 않으므로(루트 노이즈가 없다, `SelfPlayConfig`) 펼칠 때 한 번 구한다.
        self.floored_priors: list[float] = []
        # 신경망이 매긴 이 국면의 가치. 둘 차례인 쪽 시점이다.
        self.raw_value = 0.0
        self.children: list[_Node[PositionT, MoveT] | None] = []
        self.child_visits: list[int] = []
        # 자식 국면으로 가는 수를 **둔 쪽**(이 국면에서 둘 차례인 쪽) 시점의 가치 합.
        self.child_value_sums: list[float] = []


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
        # 루트에서 고를 때의 `g + logits`. 탐색 중에 바뀌지 않는다.
        noisy_logits: list[float] = (gumbel + np.asarray(root.logits)).tolist()
        schedule = considered_visits(
            min(self._config.considered, len(root.moves)), self._simulations
        )
        for considered in schedule:
            yield from self._simulate(root, noisy_logits, considered)
        return self._result(root, noisy_logits)

    def _simulate(
        self, root: _Node[PositionT, MoveT], noisy_logits: list[float], considered: int
    ) -> Steps[None]:
        """루트에서 내려가 새 국면 하나(또는 끝난 국면)에 닿고 그 가치를 거슬러 올린다."""
        path: list[tuple[_Node[PositionT, MoveT], int]] = []
        node = root
        index = _best_considered(root, noisy_logits, self._sigma(root), considered)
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
        node.child_visits = [0] * count
        node.child_value_sums = [0.0] * count
        logits, value = yield game.encode(node.position)
        indices = canonical_action_indices(game, node.position, node.moves)
        legal = logits[indices].astype(np.float64)
        shifted = legal - legal.max()
        weights = np.exp(shifted)
        priors = weights / weights.sum()
        node.logits = shifted.tolist()
        node.priors = priors.tolist()
        node.floored_priors = np.maximum(_TINY, priors).tolist()
        node.raw_value = value
        return value

    def _completed(self, node: _Node[PositionT, MoveT]) -> tuple[list[float], float]:
        """(completed Q, mixed value). 방문하지 않은 수의 Q 는 mixed value 다."""
        visits = node.child_visits
        sums = node.child_value_sums
        total = sum(visits)
        weighted = 0.0
        if total:
            visited_priors = []
            weighted_q = []
            for prior, count, value_sum in zip(node.floored_priors, visits, sums, strict=True):
                if count:
                    visited_priors.append(prior)
                    weighted_q.append(prior * (value_sum / count))
            weighted = numpy_sum(weighted_q) / numpy_sum(visited_priors)
        mixed = (node.raw_value + total * weighted) / (1 + total)
        completed = [
            value_sum / count if count else mixed
            for count, value_sum in zip(visits, sums, strict=True)
        ]
        return completed, mixed

    def _sigma(self, node: _Node[PositionT, MoveT]) -> list[float]:
        """sigma(completed Q). mctx `qtransform_completed_by_mix_value` 의 기본값과 같다."""
        completed, mixed = self._completed(node)
        low, high = min(completed), max(completed)
        if len(node.moves) < self._actions:
            # 합법수가 아닌 행동은 방문하지 않은 수라 mixed value 를 받는다.
            low, high = min(low, mixed), max(high, mixed)
        spread = max(high - low, _RESCALE_EPSILON)
        scale = (self._config.c_visit + float(max(node.child_visits))) * self._config.c_scale
        return [scale * ((value - low) / spread) for value in completed]

    def _select_interior(self, node: _Node[PositionT, MoveT]) -> int:
        """개선된 정책에서 방문 비율을 뺀 값이 가장 큰 수의 번호."""
        visits = node.child_visits
        total = sum(visits)
        if not total:
            # 방문한 수가 없으면 completed Q 가 모두 mixed value 라 sigma 가 0 이고, 개선된 정책은
            # 사전 확률 그대로다. 같은 `exp` 와 같은 합을 거쳐 비트까지 같다.
            return _argmax(node.priors)
        improved = _softmax(node.logits, self._sigma(node))
        denominator = 1 + total
        return _argmax(
            [share - count / denominator for share, count in zip(improved, visits, strict=True)]
        )

    def _result(
        self, root: _Node[PositionT, MoveT], noisy_logits: list[float]
    ) -> SearchResult[MoveT]:
        sigma = self._sigma(root)
        chosen = _best_considered(root, noisy_logits, sigma, max(root.child_visits))
        policy = np.zeros(self._game.action_space_size, dtype=np.float32)
        indices = canonical_action_indices(self._game, root.position, root.moves)
        improved = _softmax(root.logits, sigma)
        policy[indices] = improved
        completed, _ = self._completed(root)
        improved_value = sum(
            share * value for share, value in zip(improved, completed, strict=True)
        )
        # 루트 Q: PUCT(`ai.mcts`)와 같은 정의다. 자식의 가치 합은 루트에서 둘 차례인 쪽 시점이다.
        value = (root.raw_value + sum(root.child_value_sums)) / (1 + sum(root.child_visits))
        return SearchResult(
            root.moves,
            tuple(root.child_visits),
            policy,
            chosen=root.moves[chosen],
            value=value,
            improved_value=improved_value,
            surprise=_divergence(improved, root.logits),
            move_values=tuple(
                value_sum / count if count else None
                for count, value_sum in zip(root.child_visits, root.child_value_sums, strict=True)
            ),
        )


def _best_considered(
    root: _Node[PositionT, MoveT],
    noisy_logits: list[float],
    sigma: list[float],
    considered: int,
) -> int:
    """mctx `score_considered` 의 argmax. 방문 수가 `considered` 가 아닌 수는 빠진다."""
    best, best_score = 0, -math.inf
    for index, (noisy, bonus, count) in enumerate(
        zip(noisy_logits, sigma, root.child_visits, strict=True)
    ):
        if count != considered:
            continue
        score = max(_LOW_LOGIT, noisy + bonus)
        if score > best_score:
            best, best_score = index, score
    return best


def _softmax(logits: Sequence[float], sigma: Sequence[float]) -> list[float]:
    """`softmax(logits + sigma)`. 지수는 numpy 로, 합은 numpy 의 순서로 한다."""
    values = [logit + bonus for logit, bonus in zip(logits, sigma, strict=True)]
    top = max(values)
    weights: list[float] = np.exp([value - top for value in values]).tolist()
    total = numpy_sum(weights)
    return [weight / total for weight in weights]


def _divergence(policy: Sequence[float], logits: Sequence[float]) -> float:
    """`policy` 가 `softmax(logits)` 와 다른 정도, KL(policy || softmax(logits)).

    사전 확률이 0 으로 반올림되어도 유한하도록 로짓에서 바로 로그를 구한다. 반올림 오차로 음수가
    되지 않게 0 에서 자른다.
    """
    top = max(logits)
    log_total = top + math.log(sum(math.exp(logit - top) for logit in logits))
    divergence = sum(
        share * (math.log(share) - (logit - log_total))
        for share, logit in zip(policy, logits, strict=True)
        if share > 0
    )
    return max(0.0, divergence)


def _argmax(values: Sequence[float]) -> int:
    """가장 큰 값의 번호. 같으면 앞선 번호다 (`np.argmax` 와 같다)."""
    best, best_value = 0, values[0]
    for index in range(1, len(values)):
        if values[index] > best_value:
            best, best_value = index, values[index]
    return best


def numpy_sum(values: Sequence[float]) -> float:
    """`float(np.asarray(values).sum())` 와 비트까지 같은 합. numpy 가 더하는 순서를 그대로 따른다.

    numpy 2.4 의 순서다. numpy 를 올리면 `tests/test_gumbel_cost.py` 가 다른지 확인한다.

    numpy 는 0.0 에 pairwise 합을 더한다. 8개 미만은 차례로, 128개까지는 누적기 8개로 나눠 더한 뒤
    묶고, 그보다 길면 반으로 나눈다. 차례로 더하는 Python `sum` 과는 끝자리가 다를 수 있다.
    """
    return 0.0 + _pairwise(values, 0, len(values))


def _pairwise(values: Sequence[float], start: int, count: int) -> float:
    if count < _PAIRWISE_LANES:
        total = -0.0
        for index in range(start, start + count):
            total += values[index]
        return total
    if count <= _PAIRWISE_BLOCK:
        lanes = [values[start + lane] for lane in range(_PAIRWISE_LANES)]
        index = _PAIRWISE_LANES
        end = count - count % _PAIRWISE_LANES
        while index < end:
            for lane in range(_PAIRWISE_LANES):
                lanes[lane] += values[start + index + lane]
            index += _PAIRWISE_LANES
        total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + (
            (lanes[4] + lanes[5]) + (lanes[6] + lanes[7])
        )
        while index < count:
            total += values[start + index]
            index += 1
        return total
    half = count // 2
    half -= half % _PAIRWISE_LANES
    return _pairwise(values, start, half) + _pairwise(values, start + half, count - half)
