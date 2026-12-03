"""일부러 약하게 한 AI: 가끔 아무 수나 둔다."""

from __future__ import annotations

import random
from typing import Generic

from ai.base import AI
from games.base import Game, MoveT, PositionT


class CarelessAI(Generic[PositionT, MoveT]):
    """수마다 `probability` 의 확률로 합법수 중 균등 무작위로, 아니면 `ai` 가 고른 수를 둔다.

    0 이면 `ai`, 1 이면 랜덤 AI 와 같은 세기다. 둘이 같은 시드를 쓰면 실수하는 차례가 겹치므로,
    서로 두는 AI 끼리는 시드를 다르게 준다.
    """

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        ai: AI[PositionT, MoveT],
        probability: float,
        *,
        seed: int | None = None,
    ) -> None:
        if not 0 <= probability <= 1:
            raise ValueError(f"확률은 0 과 1 사이다: {probability}")
        self._ai = ai
        self._game = game
        self._probability = probability
        self._rng = random.Random(seed)

    def choose(self, position: PositionT) -> MoveT:
        # 난수 하나에서 차례로 뽑는다. 같은 시드의 난수를 둘 쓰면 실수할 때의 수가 고르지 않다.
        if self._rng.random() < self._probability:
            return self._rng.choice(self._game.legal_moves(position))
        return self._ai.choose(position)
