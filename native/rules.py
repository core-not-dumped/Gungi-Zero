"""Python 의 변형 설정과 국면을 Rust 로 넘긴다. 사거리 표는 `engine/movement.py` 한 곳에 있다."""

from __future__ import annotations

from types import ModuleType
from typing import Any

from engine.movement import MOVEMENT
from engine.pieces import Piece, PieceType, Side
from engine.position import Hand, Position
from games.mini_gungi import PLANE_TIERS, Gungi

BUILD_COMMAND = "uv run python -m scripts.build_rust"

# Rust 의 차례 번호 순서다.
SIDES = (Side.FIRST, Side.SECOND)

# 손패 한 종류의 개수를 담는 비트 수 (`rust/src/rules.rs` 의 `HAND_BITS`).
HAND_BITS = 8
# 한 편의 손패는 한 칸의 값이다. 종류마다 한 종류에 8비트이고 종류 순서는 `hand_kinds` 다.
MOST_HAND_KINDS = 4

# 지나온 국면 하나: 칸마다의 탑 뒤에 손패 칸(손패가 있는 변형이면 선수, 후수), 차례(선수 0,
# 후수 1), `ply`.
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
    """Rust 가 모르는 변형이면 `ValueError`. 손패 종류가 너무 많으면 칸 하나에 담지 못한다."""
    if len(game.config.hand_kinds) > MOST_HAND_KINDS:
        raise ValueError(f"Rust 의 손패는 {MOST_HAND_KINDS} 종류까지다: {game.config.hand_kinds}")


def rust_rules(game: Gungi) -> Any:
    """`game` 의 규칙을 아는 Rust 객체."""
    check_supported(game)
    config = game.config
    kinds = config.kinds
    return rust_module().Rules(
        width=config.width,
        height=config.height,
        max_tier=config.max_tier,
        move_limit=config.move_limit,
        repetition_limit=config.repetition_limit,
        movement=[
            [(ray.column_step, ray.row_step, ray.reach) for ray in MOVEMENT[kind]] for kind in kinds
        ],
        marshal=kinds.index(PieceType.MARSHAL),
        plane_tiers=PLANE_TIERS,
        hand_kinds=[kinds.index(kind) for kind in config.hand_kinds],
        hand_counts=[config.hand.count(kind) for kind in config.hand_kinds],
    )


def piece_codes(game: Gungi) -> dict[Piece, int]:
    """말 → Rust 의 말 번호. 0 은 빈 단이고 번호는 말 목록의 순서를 따른다 (`rust/src/rules.rs`)."""
    return {
        Piece(kind, side): kind_number * len(SIDES) + side_number + 1
        for kind_number, kind in enumerate(game.config.kinds)
        for side_number, side in enumerate(SIDES)
    }


def hand_code(game: Gungi, hand: Hand) -> int:
    """손패 → Rust 의 손패 칸. 손패 종류마다 남은 개수를 8비트씩 담는다."""
    return sum(
        hand.count(kind) << (HAND_BITS * index) for index, kind in enumerate(game.config.hand_kinds)
    )


def cells(game: Gungi, position: Position, codes: dict[Piece, int] | None = None) -> list[int]:
    """국면 하나의 칸 전부: 판의 탑들, 손패가 있는 변형이면 그 뒤에 선수와 후수의 손패."""
    codes = piece_codes(game) if codes is None else codes
    squares = [
        sum(codes[piece] << (8 * tier) for tier, piece in enumerate(tower))
        for tower in position.board
    ]
    if game.config.hand_kinds:
        squares += [hand_code(game, hand) for hand in position.hands]
    return squares


def path_nodes(game: Gungi, position: Position) -> list[PathNode]:
    """지나온 국면 전부. 새것이 뒤다."""
    codes = piece_codes(game)
    nodes = [
        (cells(game, node, codes), SIDES.index(node.side), node.ply) for node in position.path()
    ]
    return nodes[::-1]
