"""대국 화면의 조립. 창을 열지 않는다 — 클릭은 좌표로 넣고 그리기는 메모리 표면에 한다."""

from collections.abc import Iterator

import pygame
import pytest

from games.base import Player
from games.mini_gungi import Gungi
from scripts.play import OPPONENT_NAME, VARIANTS, random_opponent
from ui.app import (
    FONT_NAMES,
    LOG_LINES,
    OPPONENT_DELAY_MS,
    PANEL_LEFT,
    WINDOW_SIZE,
    App,
    Puzzle,
    PuzzleBook,
)


@pytest.fixture(autouse=True)
def fonts() -> Iterator[None]:
    pygame.font.init()
    yield
    pygame.font.quit()


def new_app() -> App:
    return App(VARIANTS, OPPONENT_NAME, random_opponent)


def press(app: App, label: str) -> None:
    [button] = [button for button in app.buttons() if button.label == label]
    app.click(button.rect.center)


def labels(app: App) -> list[str]:
    return [button.label for button in app.buttons()]


def click_square(app: App, name: str) -> None:
    assert app.session is not None
    square = app.session.game.parse_move(f"{name}-{name}").source
    app.click(app.square_rect(square).center)


def draw(app: App) -> None:
    app.draw(pygame.Surface(WINDOW_SIZE))


def wait_for_opponent(app: App) -> None:
    app.tick(1000)
    app.tick(1000 + OPPONENT_DELAY_MS)


def test_the_default_variant_is_nano() -> None:
    app = new_app()
    press(app, "대국 시작")
    assert app.session is not None
    assert app.session.game.tensor_shape[1:] == (4, 3)


def test_the_mini_variant_can_be_chosen() -> None:
    app = new_app()
    press(app, VARIANTS[1][0])
    press(app, "대국 시작")
    assert app.session is not None
    assert app.session.game.tensor_shape[1:] == (5, 5)


def test_the_nano_board_starts_from_the_play_setup() -> None:
    app = new_app()
    press(app, "대국 시작")
    assert app.session is not None
    game, position = app.session.game, app.session.position
    assert game.tensor_shape[1:] == (4, 3)
    placed = {
        name: game.tower(position, game.parse_move(f"{name}-{name}").source)
        for name in ("b1", "c1", "c2")
    }
    assert [tower[0][1] for tower in placed.values()] == ["帥", "兵", "大"]
    assert {tower[0][0] for tower in placed.values()} == {Player.FIRST}


def test_two_people_take_turns_on_the_same_screen() -> None:
    app = new_app()
    press(app, "사람")
    press(app, "대국 시작")
    click_square(app, "b1")
    click_square(app, "a1")
    wait_for_opponent(app)
    assert app.session is not None
    assert len(app.session.log) == 1
    click_square(app, "b4")
    click_square(app, "c4")
    assert len(app.session.log) == 2


def test_the_random_opponent_moves_after_a_pause() -> None:
    app = new_app()
    press(app, "▽ 후수")
    press(app, "대국 시작")
    assert app.session is not None
    assert app.session.opponent_to_move
    app.tick(1000)
    app.tick(1000 + OPPONENT_DELAY_MS - 1)
    assert app.session.log == []
    app.tick(1000 + OPPONENT_DELAY_MS)
    assert len(app.session.log) == 1
    assert app.session.position.player is Player.SECOND


def log_after_reply(digits: str) -> list[str]:
    app = new_app()
    press(app, "▽ 후수")
    for digit in digits:
        app.key(getattr(pygame, f"K_{digit}"), digit)
    press(app, "대국 시작")
    wait_for_opponent(app)
    assert app.session is not None
    return app.session.log


def test_the_seed_fixes_the_random_opponent() -> None:
    assert log_after_reply("7") == log_after_reply("7")
    assert len({log_after_reply(str(seed))[0] for seed in range(1, 10)}) > 1


def test_the_seed_is_edited_with_buttons_and_the_keyboard() -> None:
    app = new_app()
    press(app, "+")
    press(app, "+")
    press(app, "-")
    assert app.seed == 1
    app.key(pygame.K_2, "2")
    assert app.seed == 12
    app.key(pygame.K_BACKSPACE, "\b")
    app.key(pygame.K_BACKSPACE, "\b")
    app.key(pygame.K_BACKSPACE, "\b")
    assert app.seed == 0
    press(app, "-")
    assert app.seed == 0


def test_side_and_seed_are_offered_only_against_the_random_opponent() -> None:
    app = new_app()
    assert "▽ 후수" in labels(app)
    press(app, "사람")
    assert "▽ 후수" not in labels(app)
    assert "+" not in labels(app)


def test_capture_or_stack_is_chosen_with_a_button() -> None:
    app = new_app()
    press(app, "사람")
    press(app, "대국 시작")
    assert app.session is not None
    game = app.session.game
    app.session.position = game.parse("""\
     a       b       c
 4   .      ▽帥     ▽大
 3   .       .      ▽兵
 2   .       .      ▲兵
 1  ▲大     ▲帥      .
차례: ▲   ply: 0
""")
    assert "쌓기" not in labels(app)
    click_square(app, "c2")
    click_square(app, "c3")
    draw(app)
    press(app, "쌓기")
    assert app.session.log == ["1. ▲ c2-c3^"]


def test_a_new_game_can_be_started_from_the_result() -> None:
    app = new_app()
    press(app, "사람")
    press(app, "대국 시작")
    assert app.session is not None
    game: Gungi = app.session.game
    app.session.position = game.parse("""\
     a       b       c
 4   .      ▽帥      .
 3  ▲大      .       .
 2   .       .       .
 1   .      ▲帥      .
차례: ▲   ply: 4
""")
    assert app.result_text() is None
    click_square(app, "a3")
    click_square(app, "b4")
    if app.session.choosing is not None:
        press(app, "잡기")
    assert app.result_text() == "▲ 선수 승 (帥 잡기)"
    draw(app)
    press(app, "새 대국")
    assert app.session is None
    assert "대국 시작" in labels(app)


def test_earlier_moves_can_be_scrolled_back_into_view() -> None:
    app = new_app()
    press(app, "사람")
    press(app, "대국 시작")
    assert app.session is not None
    app.session.log = [str(number) for number in range(1, LOG_LINES + 6)]
    assert app.visible_log() == app.session.log[5:]
    app.scroll(2)
    assert app.visible_log() == app.session.log[3:-2]
    app.scroll(100)
    assert app.visible_log() == app.session.log[:LOG_LINES]
    app.scroll(-100)
    assert app.visible_log() == app.session.log[5:]

    app.scroll(2)
    press(app, "새 대국")
    press(app, "대국 시작")
    assert app.log_scroll == 0


@pytest.mark.parametrize("variant", [name for name, _ in VARIANTS])
def test_every_screen_draws(variant: str) -> None:
    app = new_app()
    draw(app)
    press(app, variant)
    press(app, "대국 시작")
    click_square(app, "b1")
    draw(app)
    for button in app.buttons():
        assert pygame.Rect((0, 0), WINDOW_SIZE).contains(button.rect)


def levelled_app(chosen: list[str], puzzles: dict | None = None) -> App:
    def factory(name: str):
        def make(game: Gungi, seed: int):
            chosen.append(name)
            return random_opponent(game, seed)

        return make

    names = ("랜덤 AI", "Elo 210", "Elo 405")
    levels = {VARIANTS[0][0]: [(name, factory(name)) for name in names]}
    return App(VARIANTS, OPPONENT_NAME, random_opponent, levels, puzzles)


def test_a_variant_with_levels_starts_at_the_weakest_and_can_be_made_stronger() -> None:
    chosen: list[str] = []
    app = levelled_app(chosen)
    press(app, "대국 시작")
    press(app, "새 대국")
    press(app, "강하게")
    press(app, "강하게")
    press(app, "강하게")
    press(app, "대국 시작")
    press(app, "새 대국")
    press(app, "약하게")
    press(app, "대국 시작")

    assert chosen == ["랜덤 AI", "Elo 405", "Elo 210"]
    assert app.opponent_name == "Elo 210"
    draw(app)


def test_the_levelled_opponent_button_is_just_ai() -> None:
    assert "AI" in labels(levelled_app([]))


def test_a_variant_without_levels_keeps_the_single_opponent() -> None:
    chosen: list[str] = []
    app = levelled_app(chosen)
    press(app, "강하게")
    press(app, VARIANTS[1][0])

    assert "강하게" not in labels(app)
    assert OPPONENT_NAME in labels(app)
    press(app, "대국 시작")
    assert app.opponent_name == OPPONENT_NAME
    assert chosen == []


def test_levels_are_not_offered_between_two_people() -> None:
    app = levelled_app([])
    press(app, "사람")
    assert "강하게" not in labels(app)
    draw(app)


# 묘수풀이: 두 판. 각 판에서 ▲大 로 ▽帥 를 잡으면 이긴다.
PUZZLE_BOARDS = (
    """\
     a       b       c
 4   .      ▽帥      .
 3  ▲大      .       .
 2   .       .       .
 1   .      ▲帥      .
차례: ▲   ply: 4
""",
    """\
     a       b       c
 4   .      ▽帥      .
 3   .       .      ▲大
 2   .       .       .
 1   .      ▲帥      .
차례: ▲   ply: 4
""",
)


def advise(position) -> list:
    """가짜 추천수: 합법수 앞의 셋에 50·30·20%."""
    moves = VARIANTS[0][1].legal_moves(position)[:3]
    return list(zip(moves, (0.5, 0.3, 0.2), strict=False))


def puzzle_app(chosen: list[str] | None = None) -> App:
    game = VARIANTS[0][1]
    starts = [game.parse(board) for board in PUZZLE_BOARDS]
    book = PuzzleBook((("초급", tuple(Puzzle(start, 1) for start in starts)), ("중급", ())))
    return levelled_app(chosen if chosen is not None else [], {VARIANTS[0][0]: book})


def start_puzzle(app: App) -> None:
    press(app, "묘수풀이")
    press(app, "풀기 시작")


def test_puzzles_are_offered_only_where_there_are_puzzles() -> None:
    assert "묘수풀이" not in labels(new_app())
    app = puzzle_app()
    assert "묘수풀이" in labels(app)
    press(app, VARIANTS[1][0])
    assert "묘수풀이" not in labels(app)


def test_a_puzzle_starts_at_its_position_with_the_person_to_move() -> None:
    app = puzzle_app()
    press(app, "묘수풀이")
    # 판이 없는 급수는 고를 수 없다.
    assert "초급" in labels(app) and "중급" not in labels(app)
    assert app.puzzle_title() == "초급 1/2"
    press(app, "+")
    assert app.puzzle_title() == "초급 2/2"
    press(app, "풀기 시작")

    assert app.session is not None
    assert app.session.position == VARIANTS[0][1].parse(PUZZLE_BOARDS[1])
    assert not app.session.opponent_to_move


def test_the_opponent_of_a_puzzle_is_the_chosen_level() -> None:
    chosen: list[str] = []
    app = puzzle_app(chosen)
    press(app, "묘수풀이")
    press(app, "강하게")
    press(app, "풀기 시작")

    assert chosen == ["Elo 210"]


def test_the_winning_move_solves_the_puzzle() -> None:
    app = puzzle_app()
    start_puzzle(app)

    click_square(app, "a3")
    click_square(app, "b4")

    assert app.result_text() == "성공!"


def test_a_wrong_move_keeps_the_puzzle_going_and_it_can_be_retried() -> None:
    app = puzzle_app()
    start_puzzle(app)

    click_square(app, "b1")
    click_square(app, "a1")
    assert app.result_text() is None
    draw(app)

    press(app, "다시 풀기")
    assert app.session is not None
    assert app.session.position == VARIANTS[0][1].parse(PUZZLE_BOARDS[0])
    assert app.session.human_moves == 0
    assert app._moves_text(app.session) == "내가 둔 수: 0 / 1수"


def advised_app() -> App:
    return App(VARIANTS, OPPONENT_NAME, random_opponent, advisors={VARIANTS[0][0]: advise})


def test_ai_advice_is_shown_on_the_persons_turn_until_a_move_is_played() -> None:
    app = advised_app()
    press(app, "대국 시작")
    assert app.session is not None
    position = app.session.position

    press(app, "AI 추천수")
    assert [share for _, share in app.advice] == [0.5, 0.3, 0.2]
    assert list(app.advice) == advise(position)
    draw(app)

    move = app.advice[0][0]
    app.click(app.square_rect(move.source).center)
    app.click(app.square_rect(move.target).center)
    if app.session.choosing is not None:
        press(app, "잡기")
    assert app.advice == ()
    # 상대 차례에는 물을 수 없다.
    assert "AI 추천수" not in labels(app)


def test_ai_advice_is_offered_between_two_people_and_in_puzzles() -> None:
    app = advised_app()
    press(app, "사람")
    press(app, "대국 시작")
    assert "AI 추천수" in labels(app)

    book = PuzzleBook((("초급", (Puzzle(VARIANTS[0][1].parse(PUZZLE_BOARDS[0]), 1),)),))
    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        None,
        {VARIANTS[0][0]: book},
        {VARIANTS[0][0]: advise},
    )
    start_puzzle(app)
    assert "AI 추천수" in labels(app)


def test_without_an_advisor_there_is_no_advice() -> None:
    app = new_app()
    press(app, "대국 시작")
    assert "AI 추천수" not in labels(app)
    # 추천수가 있는 것은 나노 판뿐이다.
    app = advised_app()
    press(app, VARIANTS[1][0])
    press(app, "대국 시작")
    assert "AI 추천수" not in labels(app)


def test_next_moves_on_to_the_following_puzzle_and_back_returns_to_the_list() -> None:
    app = puzzle_app()
    start_puzzle(app)

    press(app, "다음")
    assert app.puzzle_title() == "초급 2/2"
    assert app.session is not None
    assert app.session.position == VARIANTS[0][1].parse(PUZZLE_BOARDS[1])
    # 마지막 판에서는 그대로다.
    press(app, "다음")
    assert app.puzzle_title() == "초급 2/2"

    press(app, "목록")
    assert app.session is None
    assert "풀기 시작" in labels(app)


def test_the_puzzle_panel_text_fits_beside_the_board() -> None:
    app = puzzle_app()
    start_puzzle(app)
    title = app.puzzle_title()
    assert title is not None

    font = pygame.font.SysFont(FONT_NAMES, 22)
    for text in (f"{title} · 1수 안에 이기기", "실패 (같은 판 반복)", "내가 둔 수: 10 / 10수"):
        assert PANEL_LEFT + font.size(text)[0] <= WINDOW_SIZE[0]


def test_every_puzzle_screen_fits_the_window() -> None:
    app = puzzle_app()
    press(app, "묘수풀이")
    draw(app)
    press(app, "풀기 시작")
    draw(app)
    for button in app.buttons():
        assert pygame.Rect((0, 0), WINDOW_SIZE).contains(button.rect)


def test_the_advice_names_the_piece_to_move() -> None:
    app = advised_app()
    press(app, "대국 시작")
    game = VARIANTS[0][1]

    # 시작 판에서 c2 의 ▲大 를 c1 의 ▲兵 위에 쌓는 수.
    assert app.advice_piece(game.parse_move("c2-c1^")) == "c2大^"
    assert app.advice_piece(game.parse_move("b1-b2")) == "b1帥"


def test_advice_leaves_out_moves_the_ai_hardly_looked_at() -> None:
    def lopsided(position) -> list:
        moves = VARIANTS[0][1].legal_moves(position)[:3]
        return list(zip(moves, (0.985, 0.01, 0.005), strict=False))

    app = App(VARIANTS, OPPONENT_NAME, random_opponent, advisors={VARIANTS[0][0]: lopsided})
    press(app, "대국 시작")
    press(app, "AI 추천수")

    assert [share for _, share in app.advice] == [0.985, 0.01]
    draw(app)
