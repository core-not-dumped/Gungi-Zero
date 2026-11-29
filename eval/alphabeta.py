"""탐색 AI (`CONTEXT.md`): 깊이를 정해 둔 negamax 알파베타 (ADR-0010).

`games.base` 와 주입받은 평가 함수·수 순서만 쓴다. 게임마다의 평가(군의의 말 가치)는 합성 루트가
넘긴다. 반복 심화·시간 제한·전치표·정적 탐색은 없다.

- 끝난 국면은 `Game.outcome` 으로 본다. 승패는 평가 함수의 범위 밖인 `±(WIN - 루트에서의 거리)` 라
  빠른 승리를 고르고, 지는 판에서는 오래 버틴다. 무승부(반복·수 제한 포함)는 0 이다.
- 루트의 수마다 창을 좁히지 않고 정확한 점수를 낸다. 가지치기는 루트 아래에서만 한다. 그래서
  최고 점수의 수를 모두 모을 수 있고, 수 순서는 속도만 바꾼다.
- 최고 점수의 수가 여럿이면 시드 난수로 하나를 고른다. 같은 시드는 같은 수를 둔다.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Generic

from games.base import Game, MoveT, PositionT

# 승패의 점수. 평가 함수의 값은 이보다 깊이만큼 이상 작아야 한다.
WIN = 1_000_000.0

# 국면 → 둘 차례인 쪽 시점의 점수. 절댓값은 `WIN - 깊이` 보다 작다.
Evaluate = Callable[[PositionT], float]
# 국면과 그 합법수 → 먼저 볼 것부터 늘어놓은 합법수. 같은 수들이어야 한다.
Order = Callable[[PositionT, Sequence[MoveT]], Sequence[MoveT]]


def _terminal_score(
    game: Game[PositionT, MoveT], position: PositionT, distance: int
) -> float | None:
    """끝난 국면의 점수(둘 차례인 쪽 시점), 진행 중이면 `None`."""
    outcome = game.outcome(position)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0
    score = WIN - distance
    return score if outcome.winner is position.player else -score


def negamax(
    game: Game[PositionT, MoveT],
    position: PositionT,
    depth: int,
    *,
    evaluate: Evaluate[PositionT],
    order: Order[PositionT, MoveT] | None = None,
    alpha: float = -math.inf,
    beta: float = math.inf,
    distance: int = 0,
) -> float:
    """`depth` 수까지 본 `position` 의 점수(둘 차례인 쪽 시점). 창 `(alpha, beta)` 밖의 값은
    한계만 맞다(fail-soft). 창을 열어 두면 정확한 minimax 값이다. `distance` 는 루트에서의 수."""
    terminal = _terminal_score(game, position, distance)
    if terminal is not None:
        return terminal
    if depth == 0:
        return evaluate(position)
    moves: Sequence[MoveT] = game.legal_moves(position)
    if order is not None:
        moves = order(position, moves)
    best = -math.inf
    for move in moves:
        child = game.apply_move(position, move)
        score = -negamax(
            game,
            child,
            depth - 1,
            evaluate=evaluate,
            order=order,
            alpha=-beta,
            beta=-alpha,
            distance=distance + 1,
        )
        best = max(best, score)
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def root_scores(
    game: Game[PositionT, MoveT],
    position: PositionT,
    depth: int,
    *,
    evaluate: Evaluate[PositionT],
    order: Order[PositionT, MoveT] | None = None,
) -> list[tuple[MoveT, float]]:
    """합법수마다 `depth` 수까지 본 정확한 점수(둘 차례인 쪽 시점), `legal_moves` 의 순서로."""
    if depth < 1:
        raise ValueError(f"깊이는 1 이상이다: {depth}")
    return [
        (
            move,
            -negamax(
                game,
                game.apply_move(position, move),
                depth - 1,
                evaluate=evaluate,
                order=order,
                distance=1,
            ),
        )
        for move in game.legal_moves(position)
    ]


class AlphaBetaAI(Generic[PositionT, MoveT]):
    """`depth` 수까지 알파베타로 보고 최고 점수의 수를 둔다. 여럿이면 시드로 고른다."""

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        depth: int,
        *,
        evaluate: Evaluate[PositionT],
        order: Order[PositionT, MoveT] | None = None,
        seed: int | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError(f"깊이는 1 이상이다: {depth}")
        self._game = game
        self._depth = depth
        self._evaluate = evaluate
        self._order = order
        self._rng = random.Random(seed)

    @property
    def depth(self) -> int:
        return self._depth

    def best_moves(self, position: PositionT) -> list[MoveT]:
        """최고 점수의 수들, `legal_moves` 의 순서로. 수 순서와 무관하다."""
        scores = root_scores(
            self._game, position, self._depth, evaluate=self._evaluate, order=self._order
        )
        if not scores:
            raise ValueError("합법수가 없는 국면에서는 수를 고를 수 없다")
        best = max(score for _, score in scores)
        return [move for move, score in scores if score == best]

    def choose(self, position: PositionT) -> MoveT:
        return self._rng.choice(self.best_moves(position))
