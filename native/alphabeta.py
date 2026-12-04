"""Rust 로 옮긴 탐색 AI (`eval.alphabeta.AlphaBetaAI` 와 같은 수를 둔다, ADR-0012).

Rust 는 최고 점수의 수들만 구하고, 여럿 중 하나를 시드로 고르는 일은 Python 의 `random.Random` 이
한다. 그래서 시드가 같으면 Python 의 탐색 AI 와 같은 수를 둔다.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from engine.pieces import PieceType
from games.mini_gungi import AnyGungiMove, Gungi, GungiPosition
from native.rules import path_nodes, rust_rules


class NativeAlphaBetaAI:
    """`depth` 수까지 Rust 의 알파베타로 보고 최고 점수의 수를 둔다. 여럿이면 시드로 고른다.

    가치표의 값이 모두 0.5 의 배수여야 Python 과 같은 점수가 나온다.
    """

    def __init__(
        self,
        game: Gungi,
        depth: int,
        values: Mapping[PieceType, float],
        *,
        seed: int | None = None,
    ) -> None:
        if depth < 1:
            raise ValueError(f"깊이는 1 이상이다: {depth}")
        self._game = game
        self._depth = depth
        self._rules = rust_rules(game)
        self._values = [float(values[kind]) for kind in game.config.kinds]
        self._rng = random.Random(seed)

    @property
    def depth(self) -> int:
        return self._depth

    def best_moves(self, position: GungiPosition) -> list[AnyGungiMove]:
        """최고 점수의 수들, `legal_moves` 의 순서로."""
        numbers = self._rules.best_moves(
            path_nodes(self._game, position.engine_position), self._depth, self._values
        )
        if not numbers:
            raise ValueError("합법수가 없는 국면에서는 수를 고를 수 없다")
        legal = self._game.legal_moves(position)
        return [legal[number] for number in numbers]

    def choose(self, position: GungiPosition) -> AnyGungiMove:
        return self._rng.choice(self.best_moves(position))
