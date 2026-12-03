"""미들 군의(7x7). 미니 군의와 같은 엔진의 다른 설정이고 손패가 있다 (ADR-0013)."""

from __future__ import annotations

from games.mini_gungi import BASIC_KINDS, PieceType, Placement, VariantConfig

# 배치와 손패는 공식 9x9 입문 배치를 줄인 것이다 (.scratch/middle-gungi/spec.md). 말 목록의 순서는
# 신경망 입력의 순서이고, 손패의 순서는 행동 인덱스의 순서다.
MIDDLE_GUNGI = VariantConfig(
    width=7,
    height=7,
    max_tier=2,
    setup=(
        Placement(PieceType.NINJA, column=1, row=0),
        Placement(PieceType.GENERAL, column=2, row=0),
        Placement(PieceType.MARSHAL, column=3, row=0),
        Placement(PieceType.LIEUTENANT_GENERAL, column=4, row=0),
        Placement(PieceType.NINJA, column=5, row=0),
        Placement(PieceType.PAWN, column=0, row=1),
        Placement(PieceType.SAMURAI, column=2, row=1),
        Placement(PieceType.LANCE, column=3, row=1),
        Placement(PieceType.SAMURAI, column=4, row=1),
        Placement(PieceType.PAWN, column=6, row=1),
    ),
    move_limit=300,
    repetition_limit=3,
    hand=(PieceType.MAJOR_GENERAL, PieceType.LANCE, PieceType.RIDER),
    kinds=(
        *BASIC_KINDS,
        PieceType.LIEUTENANT_GENERAL,
        PieceType.SAMURAI,
        PieceType.NINJA,
        PieceType.MAJOR_GENERAL,
        PieceType.RIDER,
    ),
)
