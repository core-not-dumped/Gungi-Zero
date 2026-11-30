"""군의 탐색 AI 의 평가 함수와 수 순서 (ADR-0010)."""

from games.mini_gungi import MINI_GUNGI, Gungi
from scripts.shared.material import PIECE_VALUES, captures_first, material

MINI = Gungi(MINI_GUNGI)

# ▲: 帥, 大(6), 槍(3, 탑 아래), 兵(1) = 10. ▽: 帥, 兵(1, 탑 위), 大(6), 兵(1) = 8.
BOARD = """\
     a       b       c       d       e
 5   .       .      ▽帥      .       .
 4   .    ▽兵/▲槍    .       .       .
 3   .       .      ▽大      .       .
 2   .       .      ▲兵     ▽兵      .
 1  ▲大      .      ▲帥      .       .
차례: {player}   ply: 8
"""


def test_the_piece_values_the_league_chose() -> None:
    assert {kind.name: value for kind, value in PIECE_VALUES.items()} == {
        "MARSHAL": 0.0,
        "PAWN": 1.0,
        "LANCE": 3.0,
        "GENERAL": 6.0,
    }


def test_material_counts_frozen_pieces_from_the_side_to_move() -> None:
    assert material(MINI.parse(BOARD.format(player="▲"))) == 10 - 8
    assert material(MINI.parse(BOARD.format(player="▽"))) == 8 - 10


def test_the_initial_position_is_even() -> None:
    assert material(MINI.initial_position()) == 0


def test_captures_come_first_with_the_most_valuable_first() -> None:
    position = MINI.parse(BOARD.format(player="▲"))
    moves = MINI.legal_moves(position)

    ordered = [MINI.render_move(move) for move in captures_first(position, moves)]

    # 帥 c1 이 ▽兵 d2(1)를, 兵 c2 가 ▽大 c3(5)를 잡는다. 쌓기(c2-c3^)는 잡기가 아니다.
    assert ordered[:2] == ["c2-c3", "c1-d2"]
    rest = [MINI.render_move(move) for move in moves]
    assert ordered[2:] == [name for name in rest if name not in ordered[:2]]
