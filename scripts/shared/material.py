"""군의의 탐색 AI(`eval.alphabeta`)가 쓰는 평가 함수와 수 순서: 말 가치의 합 (ADR-0010).

말 가치표는 지어낸 값이라 fixture 처럼 소유자가 검토한다. 바꾸면 상대 패널이 바뀌어 그 전의 Optuna
점수와 비교할 수 없다 — 가치표의 지문(`piece_values_fingerprint`)을 기록에 남긴다.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from eval.alphabeta import AlphaBetaAI
from games.mini_gungi import SIDES, Gungi, GungiMove, GungiPosition, PieceType

# 처음 안 (2026-11-29). 帥 는 잡히면 끝이라 승패로 보고 가치를 두지 않는다.
PIECE_VALUES: Mapping[PieceType, float] = {
    PieceType.MARSHAL: 0.0,
    PieceType.PAWN: 1.0,
    PieceType.LANCE: 3.0,
    PieceType.GENERAL: 5.0,
}


def piece_values_fingerprint(values: Mapping[PieceType, float] = PIECE_VALUES) -> str:
    text = json.dumps({kind.name: value for kind, value in values.items()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def material(position: GungiPosition, values: Mapping[PieceType, float] = PIECE_VALUES) -> float:
    """둘 차례인 쪽 말 가치의 합 - 상대 말 가치의 합. 탑 아래에 얼어 있는 말도 그 편의 말이다."""
    side = SIDES[position.player]
    score = 0.0
    for tower in position.engine_position.board:
        for piece in tower:
            value = values[piece.kind]
            score += value if piece.owner is side else -value
    return score


def captures_first(
    position: GungiPosition,
    moves: Sequence[GungiMove],
    values: Mapping[PieceType, float] = PIECE_VALUES,
) -> list[GungiMove]:
    """잡기를 먼저(잡히는 말의 가치가 큰 순), 그다음 나머지. 같은 무리 안에서는 받은 순서다.

    잡기는 도착 칸의 적 말을 모두 없앤다. 帥 잡기는 가장 먼저 본다.
    """
    board = position.engine_position.board
    side = SIDES[position.player]

    def taken(move: GungiMove) -> float:
        if move.stack:
            return 0.0
        enemies = [piece for piece in board[move.target] if piece.owner is not side]
        if any(piece.kind is PieceType.MARSHAL for piece in enemies):
            return float("inf")
        return sum(values[piece.kind] for piece in enemies)

    ranked = [(taken(move), index, move) for index, move in enumerate(moves)]
    captures = sorted((item for item in ranked if item[0] > 0), key=lambda item: -item[0])
    rest = [item for item in ranked if item[0] <= 0]
    return [move for _, _, move in captures + rest]


def gungi_search_ai(game: Gungi, depth: int, seed: int) -> AlphaBetaAI[GungiPosition, GungiMove]:
    """군의의 탐색 AI: 말 가치의 합으로 평가하고 잡기부터 본다. torch 를 쓰지 않는다."""
    return AlphaBetaAI(game, depth, evaluate=material, order=captures_first, seed=seed)
