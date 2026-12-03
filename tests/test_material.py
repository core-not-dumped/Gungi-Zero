"""군의 탐색 AI 의 평가 함수와 수 순서 (ADR-0010)."""

from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import MINI_GUNGI, Gungi, GungiDrop
from scripts.shared.material import (
    GAME_PIECE_VALUES,
    PIECE_VALUES,
    captures_first,
    material,
    piece_values_fingerprint,
)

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


MIDDLE = Gungi(MIDDLE_GUNGI)
MIDDLE_VALUES = GAME_PIECE_VALUES["middle-gungi"]

# 손패만 다르고 판의 말은 帥 과 兵 하나씩으로 같다. 선수의 兵 이 d4 의 ▽兵 을 잡을 수 있다.
HANDS = """\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▽兵      .       .       .
 3   .       .       .      ▲兵      .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小馬 ▽槍
차례: {player}   ply: 8
"""


def test_every_middle_piece_has_a_value() -> None:
    assert set(MIDDLE_VALUES) == set(MIDDLE_GUNGI.kinds)


def test_the_pieces_in_hand_count_for_their_side() -> None:
    kinds = {kind.name: value for kind, value in MIDDLE_VALUES.items()}
    expected = kinds["MAJOR_GENERAL"] + kinds["RIDER"] - kinds["LANCE"]

    assert expected != 0
    assert material(MIDDLE.parse(HANDS.format(player="▲")), MIDDLE_VALUES) == expected
    assert material(MIDDLE.parse(HANDS.format(player="▽")), MIDDLE_VALUES) == -expected


def test_dropping_a_piece_keeps_the_material() -> None:
    position = MIDDLE.initial_position()
    drop = next(move for move in MIDDLE.legal_moves(position) if isinstance(move, GungiDrop))

    assert material(MIDDLE.apply_move(position, drop), MIDDLE_VALUES) == 0


def test_a_drop_is_not_a_capture() -> None:
    position = MIDDLE.parse(HANDS.format(player="▲"))
    moves = MIDDLE.legal_moves(position)

    first, *rest = captures_first(position, moves, MIDDLE_VALUES)

    assert MIDDLE.render_move(first) == "d3-d4"
    assert rest == [move for move in moves if move != first]
    assert any(isinstance(move, GungiDrop) for move in rest)


def test_the_mini_table_did_not_change() -> None:
    """가치표가 바뀌면 미니의 상대 패널이 바뀌어 그 전의 Optuna 점수와 비교할 수 없다."""
    assert piece_values_fingerprint() == (
        "a2fb02b0d04c8619789cd7854fae3bd921cb67672d0c28e5ca36560e89bf48c8"
    )
