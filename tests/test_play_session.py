"""칸 클릭을 수로 바꾸는 부분. 창 없이 돈다."""

import pytest

from games.base import Outcome, Player
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import (
    AnyGungiMove,
    EndReason,
    Gungi,
    GungiMove,
    GungiPosition,
    PieceType,
)
from games.nano_gungi import NANO_GUNGI
from ui.session import PlaySession

GAME = Gungi(NANO_GUNGI)

# ▲大 앞에 ▲兵 이 있다.
OWN_PIECE_AHEAD = """\
     a       b       c
 4   .      ▽帥     ▽大
 3   .       .       .
 2  ▲兵      .       .
 1  ▲大     ▲帥      .
차례: ▲   ply: 0
"""

# ▲兵 c2 앞에 ▽兵 이 있다. c2-c3 은 잡기와 쌓기가 모두 합법이다.
FACE_TO_FACE = """\
     a       b       c
 4   .      ▽帥     ▽大
 3   .       .      ▽兵
 2   .       .      ▲兵
 1  ▲大     ▲帥      .
차례: ▲   ply: 0
"""

# ▲大 이 a3 에서 b4 의 ▽帥 를 잡을 수 있다.
MARSHAL_IN_REACH = """\
     a       b       c
 4   .      ▽帥      .
 3  ▲大      .       .
 2   .       .       .
 1   .      ▲帥      .
차례: ▲   ply: 4
"""


def square(name: str) -> int:
    return GAME.geometry.square_named(name)


def session_at(text: str) -> PlaySession:
    return PlaySession(GAME, position=GAME.parse(text))


def click(session: PlaySession, *names: str) -> None:
    for name in names:
        session.click(square(name))


def targets(session: PlaySession) -> set[str]:
    return {GAME.render_move(GungiMove(target, target))[:2] for target in session.targets}


def test_a_new_session_starts_at_the_initial_position() -> None:
    session = PlaySession(GAME)
    assert session.position == GAME.initial_position()
    assert session.selected is None
    assert session.log == []
    assert session.outcome is None


def test_clicking_a_movable_piece_shows_where_it_can_go() -> None:
    session = PlaySession(GAME)
    click(session, "b1")
    assert session.selected == square("b1")
    assert targets(session) == {"a1", "a2", "b2"}


def test_clicking_a_target_plays_the_move_and_logs_it() -> None:
    session = PlaySession(GAME)
    click(session, "b1", "b2")
    assert session.position == GAME.apply_move(GAME.initial_position(), GAME.parse_move("b1-b2"))
    assert session.log == ["1. ▲ b1-b2"]
    assert session.selected is None
    assert session.targets == frozenset()


@pytest.mark.parametrize("elsewhere", ["a4", "c4", "b1"])
def test_clicking_elsewhere_releases_the_selection(elsewhere: str) -> None:
    # a4 는 상대 말, c4 는 갈 수 없는 빈칸, b1 은 고른 말 자신이다.
    session = PlaySession(GAME)
    click(session, "b1", elsewhere)
    assert session.selected is None
    assert session.position == GAME.initial_position()


def test_clicking_outside_the_board_releases_the_selection() -> None:
    session = PlaySession(GAME)
    click(session, "b1")
    session.click(None)
    assert session.selected is None


def test_clicking_another_movable_piece_selects_it_instead() -> None:
    session = PlaySession(GAME)
    click(session, "b1", "c2")
    assert session.selected == square("c2")
    assert targets(session) == {"a2", "b2", "b3", "c1", "c3", "c4"}


@pytest.mark.parametrize("name", ["b3", "a4"])
def test_a_square_without_a_movable_piece_cannot_be_selected(name: str) -> None:
    session = PlaySession(GAME)
    click(session, name)
    assert session.selected is None


@pytest.mark.parametrize(("stack", "notation"), [(False, "c2-c3x"), (True, "c2-c3^")])
def test_a_square_open_to_capture_and_stack_asks_which(stack: bool, notation: str) -> None:
    session = session_at(FACE_TO_FACE)
    click(session, "c2", "c3")
    assert session.choosing == square("c3")
    assert session.log == []

    session.choose(stack=stack)
    assert session.log == [f"1. ▲ {notation}"]
    assert session.choosing is None
    assert session.selected is None


@pytest.mark.parametrize("elsewhere", ["c3", "a1", None])
def test_clicking_the_board_while_asked_to_choose_cancels(elsewhere: str | None) -> None:
    session = session_at(FACE_TO_FACE)
    click(session, "c2", "c3")
    session.click(None if elsewhere is None else square(elsewhere))
    assert session.choosing is None
    assert session.selected is None
    assert session.position == GAME.parse(FACE_TO_FACE)


def test_choosing_without_being_asked_does_nothing() -> None:
    session = session_at(FACE_TO_FACE)
    session.choose(stack=False)
    assert session.position == GAME.parse(FACE_TO_FACE)


def test_stacking_on_an_own_piece_needs_no_choice() -> None:
    session = session_at(OWN_PIECE_AHEAD)
    click(session, "a1", "a2")
    assert session.log == ["1. ▲ a1-a2^"]
    assert session.choosing is None


def test_a_move_that_is_not_legal_is_not_played() -> None:
    session = session_at(OWN_PIECE_AHEAD)
    click(session, "b1", "a2")  # 帥 는 어디에도 못 올라간다.
    assert session.log == []
    assert session.position == GAME.parse(OWN_PIECE_AHEAD)


def test_the_game_ends_with_a_result_and_ignores_further_clicks() -> None:
    session = session_at(MARSHAL_IN_REACH)
    click(session, "a3", "b4")
    if session.choosing is not None:
        session.choose(stack=False)
    assert session.outcome is Outcome.FIRST_WINS
    assert session.end_reason is EndReason.MARSHAL_CAPTURE
    assert session.log == ["5. ▲ a3-b4x"]

    click(session, "b1")
    assert session.selected is None


def first_legal(position: GungiPosition) -> AnyGungiMove:
    return GAME.legal_moves(position)[0]


def test_the_opponent_moves_only_on_its_own_turn() -> None:
    session = PlaySession(GAME, opponent=first_legal, opponent_player=Player.SECOND)
    assert not session.opponent_to_move
    session.play_opponent()
    assert session.log == []

    click(session, "b1", "b2")
    assert session.opponent_to_move
    after_human = session.position
    session.play_opponent()
    assert session.position == GAME.apply_move(after_human, first_legal(after_human))
    assert len(session.log) == 2
    assert not session.opponent_to_move


def test_the_human_cannot_move_for_the_opponent() -> None:
    session = PlaySession(GAME, opponent=first_legal, opponent_player=Player.FIRST)
    click(session, "a1")
    assert session.selected is None
    assert session.opponent_to_move


def test_the_opponent_does_not_move_after_the_game_ends() -> None:
    session = PlaySession(
        GAME,
        opponent=first_legal,
        opponent_player=Player.SECOND,
        position=GAME.parse(MARSHAL_IN_REACH),
    )
    click(session, "a3", "b4")
    if session.choosing is not None:
        session.choose(stack=False)
    assert not session.opponent_to_move


# 묘수풀이: MARSHAL_IN_REACH 에서 ▲ 가 a3-b4 로 帥 를 잡으면 이긴다.
def puzzle_session() -> PlaySession:
    def first_move(position: GungiPosition) -> AnyGungiMove:
        return GAME.legal_moves(position)[0]

    start = GAME.parse(MARSHAL_IN_REACH)
    return PlaySession(GAME, first_move, Player.SECOND, start, puzzle=True)


def test_a_puzzle_is_solved_by_the_winning_move() -> None:
    session = puzzle_session()
    assert session.puzzle_state == "solving"

    click(session, "a3", "b4")

    assert session.puzzle_state == "solved"


def test_a_wrong_move_does_not_end_the_puzzle() -> None:
    session = puzzle_session()

    click(session, "b1", "b2")

    assert session.puzzle_state == "solving"
    assert session.opponent_to_move


def test_a_puzzle_that_ends_without_a_win_has_failed() -> None:
    session = puzzle_session()
    # 처음 국면에서 ▽ 가 둘 차례인 판으로 끝낸다: ▲帥 를 b1 에서 잡힌 판.
    session.position = GAME.parse(
        """\
     a       b       c
 4   .      ▽帥      .
 3   .       .       .
 2   .       .       .
 1   .      ▽大      .
차례: ▲   ply: 7
"""
    )

    assert session.outcome is not None
    assert session.puzzle_state == "failed"


def test_only_the_moves_played_in_the_puzzle_are_counted() -> None:
    session = puzzle_session()
    # 시작 국면까지 이미 4 수를 두었다.
    assert session.human_moves == 0

    click(session, "b1", "b2")

    assert session.human_moves == 1


def test_a_game_that_is_not_a_puzzle_has_no_puzzle_state() -> None:
    session = PlaySession(GAME)

    assert session.puzzle_state is None


def test_in_a_puzzle_the_person_is_the_side_to_move() -> None:
    def never(position: GungiPosition) -> GungiMove:
        raise AssertionError

    with pytest.raises(ValueError):
        PlaySession(GAME, never, Player.FIRST, GAME.parse(MARSHAL_IN_REACH), puzzle=True)


# 상대 말 보기: 상대 차례라면 그 말이 갈 수 있는 칸을 내 말과 따로 보여 준다.


def peek_targets(session: PlaySession) -> set[str]:
    return {GAME.render_move(GungiMove(target, target))[:2] for target in session.peek_targets}


def test_the_opponents_piece_shows_where_it_could_go_on_its_turn() -> None:
    session = session_at(FACE_TO_FACE)
    click(session, "c3")

    assert session.peeked == square("c3")
    assert session.selected is None
    assert session.targets == frozenset()
    # ▽ 차례라면 c3 의 ▽兵 이 두는 수의 도착 칸이다(c2 의 ▲兵 잡기·쌓기 포함).
    second = GAME.parse(FACE_TO_FACE.replace("차례: ▲", "차례: ▽"))
    expected = {m.target for m in GAME.piece_moves(second, square("c3"))}
    assert session.peek_targets == frozenset(expected)
    assert "c2" in peek_targets(session)
    assert session.position == GAME.parse(FACE_TO_FACE)


def test_an_own_piece_or_an_empty_square_ends_the_peek() -> None:
    session = session_at(FACE_TO_FACE)
    click(session, "c3", "c2")
    assert session.peeked is None
    assert session.selected == square("c2")

    click(session, "c3", "b3")
    assert session.peeked is None
    assert session.peek_targets == frozenset()


def test_clicking_the_peeked_piece_again_ends_the_peek() -> None:
    session = session_at(FACE_TO_FACE)
    click(session, "c3", "c3")
    assert session.peeked is None


def test_a_selected_piece_still_captures_the_opponents_piece() -> None:
    # 고른 내 말의 도착 칸에 있는 상대 말을 누르면 보기가 아니라 수다.
    session = session_at(MARSHAL_IN_REACH)
    click(session, "a3", "b4")
    assert session.peeked is None
    assert session.outcome is not None


# 손패 놓기 (미들 군의).

MIDDLE = Gungi(MIDDLE_GUNGI)
RIDER, MAJOR, LANCE = PieceType.RIDER, PieceType.MAJOR_GENERAL, PieceType.LANCE

# 앞줄이 1행이고 ▲馬 하나를 들고 있다. b1 의 ▲兵 위에는 놓아 쌓을 수 있다.
ONE_IN_HAND = """\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥     ▲兵      .      ▽兵      .       .       .
손패: ▲馬 ▽小
차례: ▲   ply: 10
"""


def middle_session() -> PlaySession:
    return PlaySession(MIDDLE, position=MIDDLE.parse(ONE_IN_HAND))


def middle_square(name: str) -> int:
    return MIDDLE.geometry.square_named(name)


def test_picking_a_hand_piece_shows_where_it_can_be_dropped() -> None:
    session = middle_session()
    session.click_hand(Player.FIRST, RIDER)
    assert session.selected_hand is RIDER
    assert session.selected is None
    assert session.targets == {middle_square(name) for name in ("b1", "c1", "e1", "f1", "g1")}


def test_clicking_a_drop_target_drops_the_piece_and_logs_it() -> None:
    session = middle_session()
    session.click_hand(Player.FIRST, RIDER)
    session.click(middle_square("e1"))
    assert session.log == ["11. ▲ 馬*e1"]
    assert session.selected_hand is None
    assert session.position.player is Player.SECOND
    assert MIDDLE.hand(session.position, Player.FIRST) == ()


def test_a_hand_piece_can_be_dropped_on_an_own_piece() -> None:
    session = middle_session()
    session.click_hand(Player.FIRST, RIDER)
    session.click(middle_square("b1"))
    # b1 을 고른 것이 아니라 놓은 것이다.
    assert session.log == ["11. ▲ 馬*b1"]
    assert MIDDLE.tower(session.position, middle_square("b1")) == (
        (Player.FIRST, "兵"),
        (Player.FIRST, "馬"),
    )


@pytest.mark.parametrize("elsewhere", ["a2", "d1", None])
def test_clicking_a_square_it_cannot_be_dropped_on_cancels(elsewhere: str | None) -> None:
    session = middle_session()
    session.click_hand(Player.FIRST, RIDER)
    session.click(None if elsewhere is None else middle_square(elsewhere))
    assert session.selected_hand is None
    assert session.log == []


def test_clicking_the_same_hand_piece_again_cancels() -> None:
    session = middle_session()
    session.click_hand(Player.FIRST, RIDER)
    session.click_hand(Player.FIRST, RIDER)
    assert session.selected_hand is None
    assert session.targets == frozenset()


def test_a_board_piece_and_a_hand_piece_are_not_selected_together() -> None:
    session = middle_session()
    session.click(middle_square("b1"))
    session.click_hand(Player.FIRST, RIDER)
    assert (session.selected, session.selected_hand) == (None, RIDER)
    # a1 은 놓을 수 없는 내 말이라 그 말을 고른다.
    session.click(middle_square("a1"))
    assert (session.selected, session.selected_hand) == (middle_square("a1"), None)


@pytest.mark.parametrize(
    ("player", "kind"),
    [
        (Player.SECOND, MAJOR),  # 상대의 손패
        (Player.FIRST, LANCE),  # 이미 놓았다
    ],
)
def test_a_hand_piece_that_cannot_be_played_is_not_selected(
    player: Player, kind: PieceType
) -> None:
    session = middle_session()
    session.click(middle_square("b1"))
    session.click_hand(player, kind)
    assert session.selected_hand is None
    # 고른 것이 있으면 푼다.
    assert session.selected is None
    assert session.targets == frozenset()


def test_a_hand_piece_is_not_selected_on_the_opponents_turn_or_after_the_end() -> None:
    def never(position: GungiPosition) -> AnyGungiMove:
        raise AssertionError

    position = MIDDLE.parse(ONE_IN_HAND)
    session = PlaySession(MIDDLE, never, Player.FIRST, position)
    session.click_hand(Player.FIRST, RIDER)
    assert session.selected_hand is None

    over = MIDDLE.parse(ONE_IN_HAND.replace("ply: 10", "ply: 300"))
    session = PlaySession(MIDDLE, position=over)
    assert session.outcome is Outcome.DRAW
    session.click_hand(Player.FIRST, RIDER)
    assert session.selected_hand is None


def test_picking_a_hand_piece_while_asked_to_choose_cancels_the_choice() -> None:
    # b1 의 ▲兵 앞에 ▽兵 이 있어 잡기와 쌓기를 고른다.
    text = ONE_IN_HAND.replace(" 2   .       . ", " 2   .      ▽兵")
    session = PlaySession(MIDDLE, position=MIDDLE.parse(text))
    session.click(middle_square("b1"))
    session.click(middle_square("b2"))
    assert session.choosing == middle_square("b2")
    session.click_hand(Player.FIRST, RIDER)
    assert session.choosing is None
    assert session.selected is None
    assert session.log == []


def test_the_opponent_can_drop() -> None:
    def drop(position: GungiPosition) -> AnyGungiMove:
        return MIDDLE.parse_move("小*f7")

    position = MIDDLE.parse(ONE_IN_HAND)
    session = PlaySession(MIDDLE, drop, Player.SECOND, position)
    session.click_hand(Player.FIRST, RIDER)
    session.click(middle_square("c1"))
    session.play_opponent()
    assert session.log == ["11. ▲ 馬*c1", "12. ▽ 小*f7"]
