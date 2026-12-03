"""군의의 탐색 AI(`eval.alphabeta`)가 쓰는 평가 함수와 수 순서: 말 가치의 합 (ADR-0010).

말 가치표는 후보(`PIECE_VALUE_CANDIDATES`)끼리 탐색 AI 리그(`scripts.compare_piece_values`)를 돌려
가장 강한 것으로 고르고, 소유자가 확인한다 (ADR-0010). Optuna 로 고르지 않는다 — 가치표는 상대
패널의 정의라 시도마다 바꾸면 점수를 비교할 수 없고, 상대를 약하게 하는 값이 뽑힌다. 바꾸면 그
전의 Optuna 점수와 비교하지 않는다. 가치표의 지문(`piece_values_fingerprint`)을 기록에 남긴다.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import partial

from eval.alphabeta import AlphaBetaAI
from games.mini_gungi import SIDES, AnyGungiMove, Gungi, GungiDrop, GungiPosition, PieceType


def piece_values(pawn: float, lance: float, general: float) -> Mapping[PieceType, float]:
    """兵·槍·大 의 가치. 帥 는 잡히면 끝이라 승패로 보고 가치를 두지 않는다."""
    return {
        PieceType.MARSHAL: 0.0,
        PieceType.PAWN: pawn,
        PieceType.LANCE: lance,
        PieceType.GENERAL: general,
    }


# 리그의 후보 (兵-槍-大). 첫 번째가 처음 안이고, 리그에서 동점이면 이것을 남긴다. 兵 을 1 로 두고
# 槍·大 의 비율만 바꾼다 — 값을 모두 몇 배 해도 고르는 수는 같다.
PIECE_VALUE_CANDIDATES: dict[str, Mapping[PieceType, float]] = {
    "1-3-5": piece_values(1.0, 3.0, 5.0),
    "1-2-3": piece_values(1.0, 2.0, 3.0),
    "1-2-4": piece_values(1.0, 2.0, 4.0),
    "1-3-6": piece_values(1.0, 3.0, 6.0),
    "1-4-7": piece_values(1.0, 4.0, 7.0),
}
# 탐색 AI 가 쓰는 가치표. ADR-0011 의 배치에서 리그가 고른 1-3-6 이다 (2026-11-30, ADR-0010).
# 1-4-7 과 같은 수를 두어 동점이었고 목록의 앞이라 골랐다. 처음 안 1-3-5 와는 2점 차이(잡음
# 수준)였다.
PIECE_VALUES: Mapping[PieceType, float] = PIECE_VALUE_CANDIDATES["1-3-6"]


def middle_piece_values(
    samurai: float,
    lance: float,
    ninja: float,
    major: float,
    rider: float,
    lieutenant: float,
    general: float,
) -> Mapping[PieceType, float]:
    """미들 군의의 侍·槍·忍·小·馬·中·大 의 가치. 兵 은 1 이다."""
    return {
        **piece_values(1.0, lance, general),
        PieceType.SAMURAI: samurai,
        PieceType.NINJA: ninja,
        PieceType.MAJOR_GENERAL: major,
        PieceType.RIDER: rider,
        PieceType.LIEUTENANT_GENERAL: lieutenant,
    }


# 미들 군의 리그의 후보 (侍·槍·忍·小·馬·中·大). 결과를 보기 전에 ADR-0013 에 적었다. 첫 번째가 처음
# 안이고 스펙의 측정에 쓴 값이다.
MIDDLE_PIECE_VALUE_CANDIDATES: dict[str, Mapping[PieceType, float]] = {
    "draft": middle_piece_values(2.5, 3.0, 3.0, 3.0, 3.0, 5.0, 6.0),
    "mobility": middle_piece_values(2.0, 2.5, 3.0, 3.0, 3.0, 6.5, 9.0),
    "flat-minors": middle_piece_values(2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 5.0),
    "big-sliders": middle_piece_values(2.5, 3.0, 3.0, 3.0, 3.0, 7.0, 9.0),
    "strong-ninja": middle_piece_values(2.5, 3.0, 4.0, 3.0, 3.0, 5.0, 6.0),
}
# 리그가 고른 값이다 (2026-12-03, ADR-0013). 둘째 mobility 와는 0.5점 차이였다.
MIDDLE_PIECE_VALUES: Mapping[PieceType, float] = MIDDLE_PIECE_VALUE_CANDIDATES["big-sliders"]

# 탐색 AI 를 두는 게임마다 가치표의 후보와 쓰는 가치표. 풀이가 있는 게임에는 없다 (ADR-0010).
GAME_PIECE_VALUE_CANDIDATES = {
    "mini-gungi": PIECE_VALUE_CANDIDATES,
    "middle-gungi": MIDDLE_PIECE_VALUE_CANDIDATES,
}
GAME_PIECE_VALUES = {"mini-gungi": PIECE_VALUES, "middle-gungi": MIDDLE_PIECE_VALUES}


def piece_values_fingerprint(values: Mapping[PieceType, float] = PIECE_VALUES) -> str:
    text = json.dumps({kind.name: value for kind, value in values.items()}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def material(position: GungiPosition, values: Mapping[PieceType, float] = PIECE_VALUES) -> float:
    """둘 차례인 쪽 말 가치의 합 - 상대 말 가치의 합. 탑 아래에 얼어 있는 말과 손패의 말도 그 편의
    말이다."""
    engine_position = position.engine_position
    side = engine_position.side
    score = 0.0
    for tower in engine_position.board:
        for piece in tower:
            value = values[piece.kind]
            score += value if piece.owner is side else -value
    for kind in engine_position.hand(side):
        score += values[kind]
    for kind in engine_position.hand(side.opponent):
        score -= values[kind]
    return score


def captures_first(
    position: GungiPosition,
    moves: Sequence[AnyGungiMove],
    values: Mapping[PieceType, float] = PIECE_VALUES,
) -> list[AnyGungiMove]:
    """잡기를 먼저(잡히는 말의 가치가 큰 순), 그다음 나머지. 같은 무리 안에서는 받은 순서다.

    잡기는 도착 칸의 적 말을 모두 없앤다. 帥 잡기는 가장 먼저 본다.
    """
    board = position.engine_position.board
    side = SIDES[position.player]

    def taken(move: AnyGungiMove) -> float:
        # 놓기는 잡기가 아니다.
        if isinstance(move, GungiDrop) or move.stack:
            return 0.0
        enemies = [piece for piece in board[move.target] if piece.owner is not side]
        if any(piece.kind is PieceType.MARSHAL for piece in enemies):
            return float("inf")
        return sum(values[piece.kind] for piece in enemies)

    ranked = [(taken(move), index, move) for index, move in enumerate(moves)]
    captures = sorted((item for item in ranked if item[0] > 0), key=lambda item: -item[0])
    rest = [item for item in ranked if item[0] <= 0]
    return [move for _, _, move in captures + rest]


def gungi_search_ai(
    game: Gungi, depth: int, seed: int, values: Mapping[PieceType, float] = PIECE_VALUES
) -> AlphaBetaAI[GungiPosition, AnyGungiMove]:
    """군의의 탐색 AI: 말 가치(`values`)의 합으로 평가하고 잡기부터 본다."""
    return AlphaBetaAI(
        game,
        depth,
        evaluate=partial(material, values=values),
        order=partial(captures_first, values=values),
        seed=seed,
    )
