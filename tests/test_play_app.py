"""대국 화면의 조립. 창을 열지 않는다 — 클릭은 좌표로 넣고 그리기는 메모리 표면에 한다."""

import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future
from dataclasses import replace
from pathlib import Path
from typing import Any

import pygame
import pytest
import torch

from ai.resnet import ResNet
from games.base import Player
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import Gungi, GungiDrop, GungiMove, PieceType
from scripts.play import OPPONENT_NAME, VARIANTS, random_opponent
from ui.app import (
    FONT_NAMES,
    HOPELESS_TEXT,
    OPPONENT_DELAY_MS,
    PANEL_LEFT,
    WINDOW_SIZE,
    App,
    Puzzle,
    PuzzleBook,
    advice_badge,
)
from ui.session import PlaySession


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
    square = app.session.game.geometry.square_named(name)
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
        name: game.tower(position, game.geometry.square_named(name)) for name in ("b1", "c1", "c2")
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


# 가짜 추천수가 내는 루트 Q(둘 차례인 쪽 시점).
ADVICE_VALUE = 0.6


def advice_of(position) -> tuple[list, float]:
    """가짜 추천수: 합법수 앞의 셋에 50·30·20%. 둘 차례인 쪽이 늘 조금 낫다고 본다."""
    moves = VARIANTS[0][1].legal_moves(position)[:3]
    return list(zip(moves, (0.5, 0.3, 0.2), strict=False)), ADVICE_VALUE


def advise(position) -> Iterator[tuple[list, float]]:
    """한 단계만 내는 가짜 추천수."""
    yield advice_of(position)


class Immediately(Executor):
    """맡긴 일을 그 자리에서 한다. 형세를 기다리지 않고 본다."""

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
        future: Future = Future()
        future.set_result(fn(*args, **kwargs))
        return future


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
    return App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        advisors={VARIANTS[0][0]: advise},
        background=Immediately(),
    )


def test_ai_advice_is_shown_on_the_persons_turn_until_a_move_is_played() -> None:
    app = advised_app()
    press(app, "대국 시작")
    assert app.session is not None
    position = app.session.position

    press(app, "AI 추천수")
    assert [share for _, share in app.advice] == [0.5, 0.3, 0.2]
    assert list(app.advice) == advice_of(position)[0]
    draw(app)

    move = app.advice[0][0]
    assert isinstance(move, GungiMove)
    app.click(app.square_rect(move.source).center)
    app.click(app.square_rect(move.target).center)
    if app.session.choosing is not None:
        press(app, "잡기")
    # 상대 차례에는 보이지 않는다.
    assert app.advice == ()


def advice_button(app: App):
    [button] = [button for button in app.buttons() if button.label == "AI 추천수"]
    return button


def test_the_advice_button_turns_the_advice_on_and_off() -> None:
    app = advised_app()
    press(app, "대국 시작")
    assert app.session is not None
    assert not advice_button(app).selected
    assert app.advice == ()

    press(app, "AI 추천수")
    assert advice_button(app).selected
    assert app.advice != ()

    # 켜 두면 상대 차례가 지나 내 차례가 올 때마다 다시 누르지 않아도 보인다.
    play_first_advice(app)
    assert app.advice == ()
    assert advice_button(app).selected
    wait_for_opponent(app)
    assert not app.session.opponent_to_move
    assert list(app.advice) == advice_of(app.session.position)[0]
    draw(app)

    press(app, "AI 추천수")
    assert not advice_button(app).selected
    assert app.advice == ()


# 버튼은 누르는 동안 내려앉고, 버튼 위에서 뗄 때 동작한다.


def test_a_button_sinks_while_held_and_acts_when_released_on_it() -> None:
    app = new_app()
    [start] = [button for button in app.buttons() if button.label == "대국 시작"]

    app.mouse_down(start.rect.center)
    [held] = [button for button in app.buttons() if button.label == "대국 시작"]
    assert held.pressed
    assert app.session is None
    draw(app)

    app.mouse_up(start.rect.center)
    assert app.session is not None


def test_releasing_off_the_button_cancels_it() -> None:
    app = new_app()
    [start] = [button for button in app.buttons() if button.label == "대국 시작"]

    app.mouse_down(start.rect.center)
    app.mouse_up((5, 5))

    assert app.session is None
    assert not any(button.pressed for button in app.buttons())


def test_a_lost_position_says_so_instead_of_recommending_a_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written: list[str] = []
    write = App._write

    def spy(self: App, surface: Any, text: str, *args: Any, **anchor: Any) -> None:
        written.append(text)
        write(self, surface, text, *args, **anchor)

    monkeypatch.setattr(App, "_write", spy)

    def lost(position) -> Iterator[tuple[list, float]]:
        yield [], -1.0

    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        advisors={VARIANTS[0][0]: lost},
        background=Immediately(),
    )
    press(app, "대국 시작")
    # 추천수를 켜지 않았으면 보이지 않는다.
    assert not app.hopeless
    draw(app)
    assert HOPELESS_TEXT not in written

    press(app, "AI 추천수")
    assert app.advice == ()
    assert app.hopeless
    draw(app)
    assert HOPELESS_TEXT in written

    press(app, "AI 추천수")
    assert not app.hopeless


def test_a_position_with_advice_is_not_lost() -> None:
    app = advised_app()
    press(app, "대국 시작")
    press(app, "AI 추천수")

    assert app.advice != ()
    assert not app.hopeless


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


def test_the_advice_badge_shows_the_rank_and_the_share_only() -> None:
    game = VARIANTS[0][1]

    # 어느 말이 어디로 가는지는 화살표가 보이고, 배지에는 순위와 확률만 적는다.
    assert advice_badge(0, game.parse_move("b1-b2"), 0.724) == "① 72%"
    # 쌓는 수는 잡는 수와 도착 칸이 같아 보이므로 "쌓기" 를 붙인다.
    assert advice_badge(1, game.parse_move("c2-c1^"), 0.2) == "② 20% 쌓기"


def test_advice_leaves_out_moves_the_ai_hardly_looked_at() -> None:
    def lopsided(position) -> Iterator[tuple[list, float]]:
        moves = VARIANTS[0][1].legal_moves(position)[:3]
        yield list(zip(moves, (0.985, 0.01, 0.005), strict=False)), 0.0

    app = App(VARIANTS, OPPONENT_NAME, random_opponent, advisors={VARIANTS[0][0]: lopsided})
    press(app, "대국 시작")
    press(app, "AI 추천수")

    assert [share for _, share in app.advice] == [0.985, 0.01]
    draw(app)


def play_first_advice(app: App) -> None:
    assert app.session is not None
    move = advice_of(app.session.position)[0][0][0]
    app.click(app.square_rect(move.source).center)
    app.click(app.square_rect(move.target).center)
    if app.session.choosing is not None:
        press(app, "잡기")


@pytest.mark.parametrize("human", ["▲ 선수", "▽ 후수"])
def test_the_standing_is_updated_on_both_turns_from_the_persons_side(human: str) -> None:
    app = advised_app()
    press(app, human)
    press(app, "대국 시작")
    assert app.session is not None
    person_to_move = human == "▲ 선수"
    if not person_to_move:
        wait_for_opponent(app)

    app.tick(0)
    # 사람 차례: 둘 차례인 쪽(사람)의 Q 0.6 은 형세 (0.6 + 1) / 2.
    assert app.standing == pytest.approx(0.8)
    draw(app)

    play_first_advice(app)
    assert app.session.opponent_to_move
    app.tick(0)
    # AI 차례: 둘 차례인 쪽(AI)이 0.6 이라 사람 쪽에서는 -0.6.
    assert app.standing == pytest.approx(0.2)
    draw(app)


def test_between_two_people_the_standing_is_seen_from_the_first_player() -> None:
    app = advised_app()
    press(app, "사람")
    press(app, "대국 시작")
    app.tick(0)
    assert app.standing == pytest.approx(0.8)

    play_first_advice(app)
    app.tick(0)
    assert app.standing == pytest.approx(0.2)


def test_without_an_advisor_there_is_no_standing() -> None:
    app = new_app()
    press(app, "대국 시작")
    app.tick(0)
    assert app.standing is None
    draw(app)


def test_the_standing_waits_for_the_search_and_keeps_the_last_one_meanwhile() -> None:
    class Later(Executor):
        def __init__(self) -> None:
            self.waiting: list[tuple[Future, Callable[[], Any]]] = []

        def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future:
            future: Future = Future()
            self.waiting.append((future, lambda: fn(*args, **kwargs)))
            return future

        def finish(self) -> None:
            for future, work in self.waiting:
                future.set_result(work())
            self.waiting.clear()

    later = Later()
    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        advisors={VARIANTS[0][0]: advise},
        background=later,
    )
    press(app, "대국 시작")
    app.tick(0)
    assert app.standing is None
    later.finish()
    app.tick(0)
    assert app.standing == pytest.approx(0.8)

    play_first_advice(app)
    app.tick(0)
    # 새 국면의 탐색이 끝나기 전에는 앞의 형세를 그대로 보인다.
    assert app.standing == pytest.approx(0.8)
    assert len(later.waiting) == 1
    later.finish()
    app.tick(0)
    assert app.standing == pytest.approx(0.2)


def test_a_finished_game_shows_its_result_as_the_standing() -> None:
    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        None,
        {
            VARIANTS[0][0]: PuzzleBook(
                (("초급", (Puzzle(VARIANTS[0][1].parse(PUZZLE_BOARDS[0]), 1),)),)
            )
        },
        {VARIANTS[0][0]: advise},
        background=Immediately(),
    )
    start_puzzle(app)
    click_square(app, "a3")
    click_square(app, "b4")
    if app.session is not None and app.session.choosing is not None:
        press(app, "잡기")
    assert app.result_text() == "성공!"
    app.tick(0)

    assert app.standing == 1.0
    draw(app)


# 후수(사람) 차례이고 ▽大 로 ▲帥 를 잡으면 이긴다.
SECOND_WINS_IN_ONE = """\
     a       b       c
 4   .      ▽帥      .
 3   .       .       .
 2  ▽大      .       .
 1   .      ▲帥      .
차례: ▽   ply: 5
"""


def test_with_a_winning_move_the_standing_leans_to_the_person(tmp_path: Path) -> None:
    from scripts.shared.levels import Level, LevelSet, advisor
    from scripts.shared.setups import SETUPS

    setup = SETUPS["nano-gungi"]
    torch.manual_seed(0)
    network = ResNet(setup.game.tensor_shape, setup.game.action_space_size, setup.network)
    path = tmp_path / "generation-0001.pt"
    torch.save(network.state_dict(), path)
    levels = LevelSet("nano-gungi", (Level(300, "network", str(path), 2),))
    advise_with_search = advisor(setup, levels, simulations=100, every=25)
    assert advise_with_search is not None
    game = VARIANTS[0][1]
    book = PuzzleBook((("초급", (Puzzle(game.parse(SECOND_WINS_IN_ONE), 1),)),))
    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        None,
        {VARIANTS[0][0]: book},
        {VARIANTS[0][0]: advise_with_search},
        background=Immediately(),
    )
    start_puzzle(app)
    assert app.session is not None and app.session.human is Player.SECOND
    app.tick(0)

    standing = app.standing
    assert standing is not None and standing > 0.75


def test_the_standing_bar_names_its_two_ends() -> None:
    app = advised_app()
    press(app, "대국 시작")
    # 왼쪽이 사람, 오른쪽이 AI. 경계가 가운데면 50:50 이다.
    assert app.standing_ends() == ("나", "AI")

    app = advised_app()
    press(app, "사람")
    press(app, "대국 시작")
    assert app.standing_ends() == ("▲", "▽")


def wait_until(app: App, condition: Callable[[], bool], seconds: float = 10.0) -> None:
    """`tick` 하며 `condition` 이 참이 될 때까지 기다린다. 추천수는 스레드에서 돈다."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "기다린 것이 오지 않았다"
        app.tick(0)
        time.sleep(0.01)


def test_the_advice_is_refined_while_the_search_goes_on() -> None:
    release = threading.Event()

    def stepwise(position) -> Iterator[tuple[list, float]]:
        first, second = VARIANTS[0][1].legal_moves(position)[:2]
        yield [(first, 0.6), (second, 0.4)], 0.1
        release.wait(10)
        yield [(second, 0.7), (first, 0.3)], 0.5

    app = App(VARIANTS, OPPONENT_NAME, random_opponent, advisors={VARIANTS[0][0]: stepwise})
    try:
        press(app, "대국 시작")
        press(app, "AI 추천수")
        # 처음에는 대충 본 결과를 보이고, 다음 단계가 오면 바꾼다.
        wait_until(app, lambda: [share for _, share in app.advice] == [0.6, 0.4])
        assert app.standing == pytest.approx(0.55)
        release.set()
        wait_until(app, lambda: [share for _, share in app.advice] == [0.7, 0.3])
        assert app.standing == pytest.approx(0.75)
    finally:
        release.set()
        app.close()


def test_a_new_position_stops_refining_the_old_one() -> None:
    stages: Counter[int] = Counter()

    def endless(position) -> Iterator[tuple[list, float]]:
        while True:
            stages[position.ply] += 1
            yield advice_of(position)
            time.sleep(0.01)

    app = App(VARIANTS, OPPONENT_NAME, random_opponent, advisors={VARIANTS[0][0]: endless})
    try:
        press(app, "사람")
        press(app, "대국 시작")
        wait_until(app, lambda: stages[0] >= 2)
        play_first_advice(app)
        # 앞 국면을 멈추고 새 국면을 다듬는다.
        wait_until(app, lambda: stages[1] >= 2)
        stopped = stages[0]
        time.sleep(0.1)
        assert stages[0] == stopped
    finally:
        app.close()


# 마우스 미리보기: 고른 말을 갈 칸에 올리면 둔 뒤의 모습을 투명하게 보인다.


def hover_square(app: App, name: str) -> None:
    assert app.session is not None
    square = app.session.game.geometry.square_named(name)
    app.hover(app.square_rect(square).center)


def test_hovering_a_target_of_the_selected_piece_previews_the_move() -> None:
    app = new_app()
    press(app, "대국 시작")
    assert app.session is not None
    game, start = app.session.game, app.session.position

    click_square(app, "b1")
    hover_square(app, "b2")

    assert app.preview == game.apply_move(start, game.parse_move("b1-b2"))
    draw(app)
    # 보기만 했을 뿐 국면은 그대로다.
    assert app.session.position == start


def test_there_is_no_preview_without_a_selected_piece_or_off_its_targets() -> None:
    app = new_app()
    press(app, "대국 시작")
    hover_square(app, "b2")
    assert app.preview is None

    click_square(app, "b1")
    hover_square(app, "c4")
    assert app.preview is None
    app.hover((0, 0))
    assert app.preview is None


def test_a_square_open_to_capture_and_stack_previews_the_capture() -> None:
    app = new_app()
    press(app, "사람")
    press(app, "대국 시작")
    game = VARIANTS[0][1]
    # c2 의 ▲兵 이 c3 의 ▽兵 을 잡거나 그 위에 쌓을 수 있다.
    position = game.parse("""\
     a       b       c
 4   .      ▽帥     ▽大
 3   .       .      ▽兵
 2   .       .      ▲兵
 1  ▲大     ▲帥      .
차례: ▲   ply: 0
""")
    app.session = PlaySession(game, position=position)

    click_square(app, "c2")
    hover_square(app, "c3")

    assert app.preview == game.apply_move(position, game.parse_move("c2-c3"))
    draw(app)


def test_there_is_no_preview_on_the_opponents_turn() -> None:
    app = new_app()
    press(app, "대국 시작")
    click_square(app, "b1")
    click_square(app, "b2")
    assert app.session is not None and app.session.opponent_to_move
    hover_square(app, "a2")
    assert app.preview is None


# 손패 놓기 (미들 군의).

MIDDLE_NAME = "미들 7x7"


def middle_app() -> App:
    app = new_app()
    press(app, MIDDLE_NAME)
    press(app, "사람")
    press(app, "대국 시작")
    return app


def click_hand(app: App, player: Player, symbol: str) -> None:
    [slot] = [s for s in app.hand_slots() if (s.owner, s.symbol) == (player, symbol)]
    app.click(slot.rect.center)


def shown_hand(app: App, player: Player) -> str:
    return "".join(s.symbol for s in app.hand_slots() if s.owner is player)


def test_the_middle_variant_can_be_chosen() -> None:
    app = middle_app()
    assert app.session is not None
    assert app.session.game.tensor_shape[1:] == (7, 7)


def test_both_hands_are_always_shown_piece_by_piece() -> None:
    app = middle_app()
    assert shown_hand(app, Player.FIRST) == shown_hand(app, Player.SECOND) == "小槍馬"
    click_hand(app, Player.FIRST, "馬")
    click_square(app, "b2")
    assert app.session is not None
    assert app.session.log == ["1. ▲ 馬*b2"]
    assert shown_hand(app, Player.FIRST) == "小槍"
    assert shown_hand(app, Player.SECOND) == "小槍馬"
    draw(app)


def test_two_pieces_of_a_kind_are_shown_twice_and_either_can_be_dropped() -> None:
    two = replace(MIDDLE_GUNGI, hand=(PieceType.MAJOR_GENERAL, PieceType.MAJOR_GENERAL))
    app = App([("두 개", Gungi(two))], OPPONENT_NAME, random_opponent)
    press(app, "사람")
    press(app, "대국 시작")
    assert app.session is not None
    assert shown_hand(app, Player.FIRST) == "小小"
    second = [slot for slot in app.hand_slots() if slot.owner is Player.FIRST][1]
    app.click(second.rect.center)
    draw(app)
    click_square(app, "b2")
    assert app.session.log == ["1. ▲ 小*b2"]
    assert shown_hand(app, Player.FIRST) == "小"


def test_the_hand_slots_do_not_cover_the_board_or_the_buttons() -> None:
    app = middle_app()
    assert app.session is not None
    window = pygame.Rect((0, 0), WINDOW_SIZE)
    rects = [slot.rect for slot in app.hand_slots()]
    others = [button.rect for button in app.buttons()]
    others += [app.square_rect(square) for square in range(49)]
    for index, rect in enumerate(rects):
        assert window.contains(rect)
        assert rect.collidelist(others) == -1
        assert rect.collidelist(rects[index + 1 :]) == -1


def test_hovering_a_drop_target_previews_the_dropped_piece() -> None:
    app = middle_app()
    click_hand(app, Player.FIRST, "馬")
    hover_square(app, "c2")
    assert app.session is not None
    game = app.session.game
    assert app.preview is not None
    assert game.tower(app.preview, game.geometry.square_named("c2")) == (
        (Player.FIRST, "侍"),
        (Player.FIRST, "馬"),
    )
    draw(app)
    # 아직 두지 않았다. 놓을 수 없는 칸에는 미리보기가 없다.
    assert app.session.log == []
    hover_square(app, "c3")
    assert app.preview is None


def test_a_picked_hand_piece_can_be_cancelled() -> None:
    app = middle_app()
    assert app.session is not None
    for cancel in (lambda: click_hand(app, Player.FIRST, "小"), lambda: app.click((5, 5))):
        click_hand(app, Player.FIRST, "小")
        assert app.session.selected_hand is not None
        draw(app)
        cancel()
        assert app.session.selected_hand is None
        assert app.session.log == []


@pytest.mark.parametrize("variant", [VARIANTS[0][0], VARIANTS[1][0]])
def test_the_variants_without_hands_show_no_hand(variant: str) -> None:
    app = new_app()
    assert app.hand_slots() == []
    press(app, variant)
    press(app, "대국 시작")
    assert app.hand_slots() == []


def test_the_random_opponent_plays_the_middle_variant_to_the_end() -> None:
    app = new_app()
    press(app, MIDDLE_NAME)
    press(app, "대국 시작")
    session = app.session
    assert session is not None
    mine = random_opponent(session.game, 3)
    while session.outcome is None:
        if not session.opponent_to_move:
            move = mine(session.position)
            if isinstance(move, GungiDrop):
                session.click_hand(session.position.player, move.kind)
                session.click(move.target)
            else:
                session.click(move.source)
                session.click(move.target)
                if session.choosing is not None:
                    session.choose(stack=move.stack)
        wait_for_opponent(app)
    draw(app)
    assert app.result_text() is not None


def test_a_recommended_drop_is_drawn() -> None:
    def advise(position) -> Iterator[tuple[list, float]]:
        game = VARIANTS[2][1]
        yield [(game.parse_move("小*b2"), 0.6), (game.parse_move("馬*b2"), 0.4)], 0.1

    app = App(
        VARIANTS,
        OPPONENT_NAME,
        random_opponent,
        advisors={MIDDLE_NAME: advise},
        background=Immediately(),
    )
    press(app, MIDDLE_NAME)
    press(app, "대국 시작")
    press(app, "AI 추천수")
    assert [share for _, share in app.advice] == [0.6, 0.4]
    draw(app)
