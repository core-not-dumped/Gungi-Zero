"""Python 의 변형 설정과 국면을 Rust 로 넘긴다. 사거리 표는 `engine/movement.py` 한 곳에 있다."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from engine.movement import MOVEMENT
from engine.pieces import Piece, PieceType, Side
from engine.position import Position, Tower
from games.mini_gungi import BASIC_KINDS, PLANE_TIERS, Gungi

BUILD_COMMAND = "uv run python -m scripts.build_rust"

# Rust 의 차례 번호 순서다.
SIDES = (Side.FIRST, Side.SECOND)

# 지나온 국면 하나: 칸마다의 탑, 차례(선수 0, 후수 1), `ply`.
PathNode = tuple[list[int], int, int]


class RustModuleMissing(RuntimeError):
    """컴파일한 Rust 모듈이 없다."""


def rust_module() -> ModuleType:
    """컴파일한 모듈 `gungi_rust`. 없으면 만드는 방법을 알려 주며 `RustModuleMissing` 이다."""
    try:
        import gungi_rust
    except ImportError as error:
        raise RustModuleMissing(
            f"Rust 모듈 gungi_rust 가 없다. 먼저 빌드한다: {BUILD_COMMAND}"
        ) from error
    return gungi_rust


def check_supported(game: Gungi) -> None:
    """Rust 가 아직 모르는 규칙(손패, 나노·미니에 없는 말)을 쓰는 변형이면 `ValueError`."""
    if game.config.hand:
        raise ValueError("Rust 는 손패 놓기를 아직 모른다 (.scratch/middle-gungi/issues/03)")
    # 말 번호(`_PIECE_CODES`)가 변형과 상관없이 나노·미니의 목록으로 고정돼 있다.
    if game.config.kinds != BASIC_KINDS:
        raise ValueError(f"Rust 는 나노와 미니의 말만 안다: {game.config.kinds}")


def rust_rules(game: Gungi) -> Any:
    """`game` 의 규칙을 아는 Rust 객체."""
    check_supported(game)
    config = game.config
    return rust_module().Rules(
        width=config.width,
        height=config.height,
        max_tier=config.max_tier,
        move_limit=config.move_limit,
        repetition_limit=config.repetition_limit,
        movement=[
            [(ray.column_step, ray.row_step, ray.reach) for ray in MOVEMENT[kind]]
            for kind in BASIC_KINDS
        ],
        marshal=BASIC_KINDS.index(PieceType.MARSHAL),
        plane_tiers=PLANE_TIERS,
    )


# 말 → Rust 의 말 번호. 0 은 빈 단이다 (`rust/src/rules.rs`).
_PIECE_CODES = {
    Piece(kind, side): kind_number * len(SIDES) + side_number + 1
    for kind_number, kind in enumerate(BASIC_KINDS)
    for side_number, side in enumerate(SIDES)
}


def tower_code(tower: Tower) -> int:
    """탑 → Rust 의 탑. 아래(1단)부터 한 단에 8비트다."""
    code = 0
    for tier, piece in enumerate(tower):
        code |= _PIECE_CODES[piece] << (8 * tier)
    return code


def path_nodes(position: Position) -> list[PathNode]:
    """지나온 국면 전부. 새것이 뒤다."""
    nodes = [
        ([tower_code(tower) for tower in node.board], SIDES.index(node.side), node.ply)
        for node in position.path()
    ]
    return nodes[::-1]
