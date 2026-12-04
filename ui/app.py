"""pygame 대국 화면. 설정 화면과 대국 화면을 그리고, 입력을 `PlaySession` 에 넘긴다.

게임 변형, 사람이 아닌 상대, 묘수풀이, AI 추천수는 밖에서 받는다 (`scripts/play.py`).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import pygame

from games.base import Player
from games.mini_gungi import (
    AnyGungiMove,
    EndReason,
    Gungi,
    GungiDrop,
    GungiPosition,
    PieceType,
    TowerView,
    is_stack,
)
from ui.session import Opponent, PlaySession

# (게임, 시드) 를 받아 새 대국의 상대를 만든다.
OpponentFactory = Callable[[Gungi, int], Opponent]
# 국면의 AI 추천수와 형세를 탐색을 늘려 가며 단계마다 낸다: ((수, 확률)들, 루트 Q). 확률이 큰
# 수부터이고 루트 Q 는 둘 차례인 쪽 시점의 기대 결과(-1 과 1 사이)다. (수, 확률)들이 비어 있으면
# 어떤 수를 두어도 바로 다음 수에 진다는 뜻이다.
Advisor = Callable[[GungiPosition], Iterator[tuple[Sequence[tuple[AnyGungiMove, float]], float]]]
# 보여 주는 추천수의 수와, 1위가 아니면 보여 주는 최소 확률. 거의 안 본 수는 빼야 읽힌다.
ADVICE_MOVES = 3
ADVICE_MIN_SHARE = 0.01

WINDOW_SIZE = (900, 640)
# 상대가 두기 전에 쉬는 시간. 사람이 자기가 둔 수를 볼 틈이다.
OPPONENT_DELAY_MS = 600
FRAMES_PER_SECOND = 30
MAX_SEED_DIGITS = 9

BOARD_LEFT, BOARD_TOP = 50, 60
BOARD_SPAN = 500
MAX_CELL = 110
PANEL_LEFT = 590
# 패널의 AI 추천수 목록. 지금까지 둔 수(기보)는 번잡해 화면에 적지 않는다(소유자 결정,
# 2026-12-02). 기보는 `PlaySession.log` 에 남는다.
ADVICE_TOP = 270
ADVICE_LINE = 24
# 추천수 대신 보이는 글: 어떤 수를 두어도 바로 다음 수에 질 때.
HOPELESS_TEXT = "어떤 수를 두어도 집니다"
# 패널의 손패. 판에서처럼 ▽ 가 위다. 이름 줄 아래에 남은 말을 하나씩 늘어놓는다.
HAND_TOPS = {Player.SECOND: 410, Player.FIRST: 510}
HAND_TITLE = 28
HAND_SLOT = (64, 42)
HAND_GAP = 12
# 판 아래의 형세 막대.
STANDING_TOP = 590
STANDING_WIDTH = 420
STANDING_HEIGHT = 18

# 한자와 ▲▽ 를 가진 글꼴. 앞에서부터 설치된 것을 쓴다.
FONT_NAMES = "malgungothic,applesdgothicneo,notosanscjkkr,notosanscjk,nanumgothic,microsoftyahei"

BACKGROUND = (44, 40, 36)
TEXT = (240, 234, 222)
CELL = (214, 178, 122)
CELL_BORDER = (96, 70, 40)
SELECTED = (250, 222, 90)
CHOOSING = (240, 140, 60)
TARGET = (40, 130, 70)
# 상대 말 보기: 누른 상대 말의 칸과 그 말이 갈 수 있는 칸. 내 말(노랑·초록)과 가르려고 붉다.
PEEKED = (226, 150, 138)
PEEK_TARGET = (176, 40, 40)
# 마우스 미리보기의 불투명도(0~255): 도착 칸의 둔 뒤 탑과, 출발 칸에 흐리게 남는 떠나는 말.
PREVIEW_ALPHA = 150
LEAVING_ALPHA = 60
# 추천수 순위마다의 색과 표시. 1위부터다.
ADVICE_COLORS = ((40, 90, 220), (200, 90, 20), (140, 50, 170))
RANK_MARKS = ("①", "②", "③")
BADGE_TEXT = (255, 255, 255)
# 추천수 화살표의 불투명도(0~255). 1위는 진하게, 나머지는 옅게 그려 말이 비쳐 보이게 한다.
ADVICE_ARROW_ALPHA = (200, 140, 140)
# 형세 막대의 사람 쪽과 상대 쪽.
STANDING_MINE = (236, 214, 160)
STANDING_THEIRS = (96, 70, 40)
BUTTON = (84, 76, 66)
# 버튼이 떠 있는 높이와 그림자, 누르는 동안 면을 어둡게 하는 비율.
BUTTON_LIFT = 3
BUTTON_SHADOW = (24, 21, 18)
BUTTON_PRESSED_SHADE = 0.8
BUTTON_SELECTED = (166, 112, 48)
# 주인별 (말 바탕, 말 글자).
PIECE_COLORS = {
    Player.FIRST: ((30, 28, 26), (250, 246, 238)),
    Player.SECOND: ((252, 250, 244), (150, 30, 30)),
}

PLAYER_NAMES = {Player.FIRST: "▲ 선수", Player.SECOND: "▽ 후수"}
END_REASON_NAMES = {
    EndReason.MARSHAL_CAPTURE: "帥 잡기",
    EndReason.NO_LEGAL_MOVES: "합법수 없음",
    EndReason.REPETITION: "같은 판 반복",
    EndReason.MOVE_LIMIT: "수 제한",
}


@dataclass(frozen=True)
class Puzzle:
    """묘수풀이 한 판. `position` 에서 둘 차례인 쪽(사람)이 이론상 이긴다."""

    position: GungiPosition
    # 완벽한 수비를 상대로 이길 때까지 사람이 두는 수.
    moves_to_win: int


@dataclass(frozen=True)
class PuzzleBook:
    """한 변형의 묘수풀이. `tiers` 는 (급수 이름, 판들)이고 쉬운 것부터다."""

    tiers: tuple[tuple[str, tuple[Puzzle, ...]], ...]


@dataclass(frozen=True)
class _Evaluation:
    """한 대국의 한 국면에 대해 추천수를 물은 결과(`Advisor`)."""

    session: PlaySession
    position: GungiPosition
    ranked: tuple[tuple[AnyGungiMove, float], ...]
    value: float


@dataclass(frozen=True)
class _Asking:
    """`background` 에서 다듬고 있는 한 국면의 추천수. `stop` 이 서면 다음 단계에서 멈춘다."""

    session: PlaySession
    position: GungiPosition
    future: Future[None]
    stop: threading.Event


@dataclass(frozen=True)
class HandSlot:
    """화면에 있는 손패의 말 하나."""

    owner: Player
    kind: PieceType
    symbol: str
    rect: pygame.Rect


@dataclass(frozen=True)
class Button:
    label: str
    rect: pygame.Rect
    action: Callable[[], None]
    selected: bool = False
    # 마우스로 누르고 있는 동안. 내려앉아 보인다.
    pressed: bool = False


class App:
    """화면 하나의 상태. `session` 이 없으면 설정 화면이다."""

    def __init__(
        self,
        variants: Sequence[tuple[str, Gungi]],
        opponent_name: str,
        make_opponent: OpponentFactory,
        levels: Mapping[str, Sequence[tuple[str, OpponentFactory]]] | None = None,
        puzzles: Mapping[str, PuzzleBook] | None = None,
        advisors: Mapping[str, Advisor] | None = None,
        background: Executor | None = None,
    ) -> None:
        """`variants` 는 (이름, 게임) 목록이고 첫 번째가 기본이다.

        `levels` 는 변형 이름마다의 난이도 목록 (이름, 상대)이고 약한 것부터다. 난이도가 있는
        변형에서는 `opponent_name`·`make_opponent` 대신 고른 난이도의 상대가 둔다.

        `puzzles` 는 변형 이름마다의 묘수풀이다. 있는 변형에서는 상대로 "묘수풀이" 를 고를 수
        있고, 상대는 대국과 같은 난이도 목록에서 고른다.

        `advisors` 는 변형 이름마다의 AI 추천수다. 있는 변형에서는 사람 차례에 추천수를 볼 수 있고,
        양쪽 차례 모두 형세를 막대로 본다. 추천수는 국면이 바뀔 때마다 `background`(기본은 스레드
        하나)에서 물어 화면이 멈추지 않는다.
        """
        self._variants = tuple(variants)
        self._default_opponent = (opponent_name, make_opponent)
        self._levels = {name: tuple(options) for name, options in (levels or {}).items()}
        self._puzzles = {
            name: book for name, book in (puzzles or {}).items() if any(t[1] for t in book.tiers)
        }
        self._level = 0
        self._variant = 0
        self._vs_opponent = True
        self._puzzle_mode = False
        self._tier = 0
        self._puzzle = 0
        self._advisors = dict(advisors or {})
        self._background = background
        if self._background is None and self._advisors:
            self._background = ThreadPoolExecutor(1, thread_name_prefix="advisor")
        self._asking: _Asking | None = None
        self._asked: tuple[PlaySession, GungiPosition] | None = None
        """마지막으로 추천수를 묻기 시작한 (대국, 국면). 같은 국면은 다시 묻지 않는다."""
        self._evaluation: _Evaluation | None = None
        """마지막으로 받은 단계의 추천수. `background` 가 단계마다 바꾸고, 국면이 바뀌어도 새
        결과가 올 때까지 남는다."""
        self._advice_on = False
        """추천수를 켰는가. 켜 두면 사람 차례마다 보인다."""
        self._pressed: tuple[str, tuple[int, ...]] | None = None
        """마우스로 누르고 있는 버튼의 (이름, 자리)."""
        self._session_puzzle: tuple[int, int] | None = None
        """지금 두는 묘수풀이의 (급수, 번호)."""
        self._human = Player.FIRST
        self.seed = 0
        self.session: PlaySession | None = None
        self._opponent_due: int | None = None
        self._hovered: int | None = None
        """마우스가 올라간 칸. 판 밖이면 `None` 이다."""
        self._fonts: dict[int, pygame.font.Font] = {}

    # 상대

    def _variant_levels(self) -> tuple[tuple[str, OpponentFactory], ...]:
        return self._levels.get(self._variants[self._variant][0], ())

    def _opponent(self) -> tuple[str, OpponentFactory]:
        levels = self._variant_levels()
        return levels[self._level] if levels else self._default_opponent

    @property
    def opponent_name(self) -> str:
        """지금 고른 변형과 난이도에서 두는 상대의 이름."""
        return self._opponent()[0]

    # 묘수풀이

    def _book(self) -> PuzzleBook | None:
        return self._puzzles.get(self._variants[self._variant][0])

    def _tier_puzzles(self) -> tuple[Puzzle, ...]:
        book = self._book()
        return () if book is None else book.tiers[self._tier][1]

    def _book_puzzle(self, tier: int, number: int) -> Puzzle:
        book = self._book()
        assert book is not None
        return book.tiers[tier][1][number]

    def _moves_text(self, session: PlaySession) -> str:
        """묘수풀이에서 내가 둔 수와 그 문제의 목표 수."""
        assert self._session_puzzle is not None
        target = self._book_puzzle(*self._session_puzzle).moves_to_win
        return f"내가 둔 수: {session.human_moves} / {target}수"

    def puzzle_title(self) -> str | None:
        """지금 두거나 고른 묘수풀이의 이름. 묘수풀이가 아니면 `None` 이다."""
        book = self._book()
        if book is None or not self._puzzle_mode:
            return None
        tier, number = self._session_puzzle or (self._tier, self._puzzle)
        name, puzzles = book.tiers[tier]
        return f"{name} {number + 1}/{len(puzzles)}"

    # 입력

    def click(self, point: tuple[int, int]) -> None:
        """누르고 바로 뗀다."""
        self.mouse_down(point)
        self.mouse_up(point)

    def mouse_down(self, point: tuple[int, int]) -> None:
        """버튼이면 누른 채로 두고(뗄 때 동작한다), 손패나 판이면 바로 누른다."""
        for button in self.buttons():
            if button.rect.collidepoint(point):
                self._pressed = (button.label, tuple(button.rect))
                return
        if self.session is None:
            return
        for slot in self.hand_slots():
            if slot.rect.collidepoint(point):
                self.session.click_hand(slot.owner, slot.kind)
                return
        self.session.click(self._square_at(self.session, point))

    def mouse_up(self, point: tuple[int, int]) -> None:
        """누른 버튼 위에서 떼면 그 버튼이 동작한다. 밖에서 떼면 취소다."""
        pressed, self._pressed = self._pressed, None
        for button in self.buttons():
            if (button.label, tuple(button.rect)) == pressed and button.rect.collidepoint(point):
                button.action()
                return

    def key(self, key: int, text: str) -> None:
        """설정 화면에서 시드를 숫자와 백스페이스로 고친다."""
        if self.session is not None:
            return
        if key == pygame.K_BACKSPACE:
            self.seed //= 10
        elif len(text) == 1 and text in "0123456789":
            typed = self.seed * 10 + int(text)
            if len(str(typed)) <= MAX_SEED_DIGITS:
                self.seed = typed

    def hover(self, point: tuple[int, int]) -> None:
        """마우스가 `point` 로 움직였다."""
        session = self.session
        self._hovered = None if session is None else self._square_at(session, point)

    @property
    def preview_move(self) -> AnyGungiMove | None:
        """고른 내 말이나 손패를 마우스가 올라간 칸에 두는 수. 잡기와 쌓기가 둘 다 되면 잡기다."""
        session = self.session
        if session is None or session.choosing is not None:
            return None
        moves = [move for move in session.selected_moves if move.target == self._hovered]
        return min(moves, key=is_stack, default=None)

    @property
    def preview(self) -> GungiPosition | None:
        """`preview_move` 를 둔 뒤의 국면. 화면에 투명하게 겹쳐 보인다."""
        move = self.preview_move
        if move is None or self.session is None:
            return None
        return self.session.game.apply_move(self.session.position, move)

    def tick(self, now_ms: int) -> None:
        """상대의 차례가 되고 `OPPONENT_DELAY_MS` 가 지나면 상대가 두고, 형세를 갱신한다.
        상대가 둔 국면도 같은 틱에 묻는다."""
        if self.session is None or not self.session.opponent_to_move:
            self._opponent_due = None
        elif self._opponent_due is None:
            self._opponent_due = now_ms + OPPONENT_DELAY_MS
        elif now_ms >= self._opponent_due:
            self._opponent_due = None
            self.session.play_opponent()
        self._refresh_evaluation()

    def _start(self) -> None:
        game = self._variants[self._variant][1]
        book = self._book()
        if self._puzzle_mode and book is not None:
            self._start_puzzle(book, self._tier, self._puzzle)
            return
        self._session_puzzle = None
        if self._vs_opponent:
            opponent = self._opponent()[1](game, self.seed)
            self.session = PlaySession(game, opponent, self._human.opponent)
        else:
            self.session = PlaySession(game)
        self._opponent_due = None

    def _start_puzzle(self, book: PuzzleBook, tier: int, number: int) -> None:
        game = self._variants[self._variant][1]
        puzzle = book.tiers[tier][1][number]
        human = puzzle.position.player
        opponent = self._opponent()[1](game, self.seed)
        self.session = PlaySession(game, opponent, human.opponent, puzzle.position, puzzle=True)
        self._session_puzzle = (tier, number)
        self._tier, self._puzzle = tier, number
        self._opponent_due = None

    def _retry(self) -> None:
        book = self._book()
        if book is not None and self._session_puzzle is not None:
            self._start_puzzle(book, *self._session_puzzle)

    def _next_puzzle(self) -> None:
        book = self._book()
        if book is None or self._session_puzzle is None:
            return
        tier, number = self._session_puzzle
        if number + 1 < len(book.tiers[tier][1]):
            self._start_puzzle(book, tier, number + 1)
        elif tier + 1 < len(book.tiers) and book.tiers[tier + 1][1]:
            self._start_puzzle(book, tier + 1, 0)

    def close(self) -> None:
        """묻고 있는 추천수를 버리고 `background` 를 닫는다."""
        if self._asking is not None:
            self._asking.stop.set()
        if self._background is not None:
            self._background.shutdown(wait=False, cancel_futures=True)

    # 추천수와 형세

    def _advisor(self) -> Advisor | None:
        return self._advisors.get(self._variants[self._variant][0])

    def _refresh_evaluation(self) -> None:
        """지금 국면의 추천수를 아직 묻지 않았으면 묻는다. 한 번에 한 국면만 다듬는다 — 국면이
        바뀌면 다듬던 것을 다음 단계에서 멈추게 하고, 멈춘 뒤에 새 국면을 묻는다."""
        session = self.session
        asking = self._asking
        if asking is not None:
            if not asking.future.done():
                current = (
                    asking.session is session
                    and session is not None
                    and asking.position == session.position
                )
                if not current:
                    asking.stop.set()
                return
            self._asking = None
            # 탐색에서 난 예외를 여기서 올린다.
            asking.future.result()
        advisor = self._advisor()
        if session is None or advisor is None or session.outcome is not None:
            return
        position = session.position
        asked = self._asked
        if asked is not None and asked[0] is session and asked[1] == position:
            return
        assert self._background is not None
        stop = threading.Event()
        future = self._background.submit(_evaluate, advisor, session, position, stop, self._receive)
        self._asking = _Asking(session, position, future, stop)
        self._asked = (session, position)

    def _receive(self, evaluation: _Evaluation) -> None:
        """`background` 가 단계마다 부른다."""
        self._evaluation = evaluation

    @property
    def standing(self) -> float | None:
        """형세: 사람 쪽(사람끼리면 선수 쪽)에서 본 기대 결과를 0(짐)과 1(이김) 사이로. 루트 Q 를
        (Q + 1) / 2 로 바꾼다. 끝난 대국은 결과이고, 추천수가 없으면 `None` 이다."""
        session = self.session
        if session is None or self._advisor() is None:
            return None
        side = session.human or Player.FIRST
        outcome = session.outcome
        if outcome is not None:
            return 0.5 if outcome.winner is None else float(outcome.winner is side)
        evaluation = self._evaluation
        if evaluation is None or evaluation.session is not session:
            return None
        value = evaluation.value if evaluation.position.player is side else -evaluation.value
        return (value + 1) / 2

    @property
    def advice(self) -> tuple[tuple[AnyGungiMove, float], ...]:
        """지금 국면의 AI 추천수. 켜 두었고 사람 차례일 때만 보이며, 탐색이 단계를 마칠 때마다
        다듬어진다. 첫 단계가 아직 오지 않았거나 어떤 수를 두어도 지면(`hopeless`) 비어 있다."""
        evaluation = self._advised()
        if evaluation is None:
            return ()
        ranked = evaluation.ranked
        shown = ranked[:1] + tuple(pair for pair in ranked[1:] if pair[1] >= ADVICE_MIN_SHARE)
        return shown[:ADVICE_MOVES]

    @property
    def hopeless(self) -> bool:
        """추천수를 보일 때인데, 어떤 수를 두어도 바로 다음 수에 지는지."""
        evaluation = self._advised()
        return evaluation is not None and not evaluation.ranked

    def _advised(self) -> _Evaluation | None:
        """지금 보일 추천수의 결과. 꺼 두었거나, 사람 차례가 아니거나, 아직 오지 않았으면 `None`."""
        session = self.session
        evaluation = self._evaluation
        if (
            session is None
            or evaluation is None
            or not self._advice_on
            or not self._can_ask_advice()
            or evaluation.session is not session
            or evaluation.position != session.position
        ):
            return None
        return evaluation

    def _can_ask_advice(self) -> bool:
        session = self.session
        return (
            session is not None
            and self._advisor() is not None
            and session.outcome is None
            and not session.opponent_to_move
            and session.choosing is None
        )

    def _toggle_advice(self) -> None:
        self._advice_on = not self._advice_on
        self._refresh_evaluation()

    def _back_to_setup(self) -> None:
        self.session = None
        self._session_puzzle = None

    def _set_variant(self, variant: int) -> None:
        if variant != self._variant:
            self._level = 0
            self._tier = self._puzzle = 0
        self._variant = variant
        if self._book() is None:
            self._puzzle_mode = False

    def _set_tier(self, tier: int) -> None:
        self._tier = tier
        self._puzzle = 0

    def _add_puzzle(self, amount: int) -> None:
        self._puzzle = min(max(self._puzzle + amount, 0), len(self._tier_puzzles()) - 1)

    def _add_level(self, amount: int) -> None:
        self._level = min(max(self._level + amount, 0), len(self._variant_levels()) - 1)

    def _set_mode(self, vs_opponent: bool, puzzle: bool) -> None:
        self._vs_opponent = vs_opponent
        self._puzzle_mode = puzzle

    def _set_human(self, human: Player) -> None:
        self._human = human

    def _add_seed(self, amount: int) -> None:
        self.seed = min(max(self.seed + amount, 0), 10**MAX_SEED_DIGITS - 1)

    # 배치

    def buttons(self) -> list[Button]:
        """지금 화면에 있는 버튼. 그리기와 클릭이 같은 목록을 본다. 누르고 있는 버튼은
        `pressed` 다."""
        pressed = self._pressed
        return [
            replace(button, pressed=True)
            if (button.label, tuple(button.rect)) == pressed
            else button
            for button in self._layout_buttons()
        ]

    def _layout_buttons(self) -> list[Button]:
        if self.session is None:
            return self._setup_buttons()
        if self._session_puzzle is None:
            back = Button("새 대국", pygame.Rect(PANEL_LEFT, 20, 140, 40), self._back_to_setup)
            buttons = [back]
        else:
            buttons = [
                Button("목록", pygame.Rect(PANEL_LEFT, 20, 80, 40), self._back_to_setup),
                Button("다시 풀기", pygame.Rect(PANEL_LEFT + 90, 20, 110, 40), self._retry),
                Button("다음", pygame.Rect(PANEL_LEFT + 210, 20, 80, 40), self._next_puzzle),
            ]
        if self.session.choosing is not None:
            for index, (label, stack) in enumerate((("잡기", False), ("쌓기", True))):
                rect = pygame.Rect(PANEL_LEFT + index * 130, 200, 120, 44)
                buttons.append(Button(label, rect, partial(self.session.choose, stack=stack)))
        elif self._advisor() is not None and self.session.outcome is None:
            # 켜고 끄는 스위치다. 상대 차례에도 끌 수 있게 둔다.
            rect = pygame.Rect(PANEL_LEFT, 200, 140, 44)
            buttons.append(Button("AI 추천수", rect, self._toggle_advice, self._advice_on))
        return buttons

    def _setup_buttons(self) -> list[Button]:
        def option(
            label: str, column: int, top: int, action: Callable[[], None], on: bool
        ) -> Button:
            return Button(label, pygame.Rect(260 + column * 190, top, 170, 44), action, on)

        buttons = [
            option(name, index, 130, partial(self._set_variant, index), index == self._variant)
            for index, (name, _) in enumerate(self._variants)
        ]
        ai_label = "AI" if self._variant_levels() else self.opponent_name
        modes = [("사람", False, False), (ai_label, True, False)]
        if self._book() is not None:
            modes.append(("묘수풀이", True, True))
        buttons += [
            option(
                label,
                index,
                210,
                partial(self._set_mode, vs, puzzle),
                (vs, puzzle) == (self._vs_opponent, self._puzzle_mode),
            )
            for index, (label, vs, puzzle) in enumerate(modes)
        ]
        book = self._book()
        if self._puzzle_mode and book is not None:
            buttons += [
                option(name, index, 290, partial(self._set_tier, index), index == self._tier)
                for index, (name, puzzles) in enumerate(book.tiers)
                if puzzles
            ]
            buttons += [
                Button("-", pygame.Rect(260, 370, 50, 44), partial(self._add_puzzle, -1)),
                Button("+", pygame.Rect(500, 370, 50, 44), partial(self._add_puzzle, 1)),
            ]
        elif self._vs_opponent:
            buttons += [
                option(
                    PLAYER_NAMES[player],
                    index,
                    290,
                    partial(self._set_human, player),
                    player is self._human,
                )
                for index, player in enumerate(Player)
            ]
            buttons += [
                Button("-", pygame.Rect(260, 370, 50, 44), partial(self._add_seed, -1)),
                Button("+", pygame.Rect(500, 370, 50, 44), partial(self._add_seed, 1)),
            ]
        if self._vs_opponent and self._variant_levels():
            buttons += [
                Button("약하게", pygame.Rect(260, 430, 90, 44), partial(self._add_level, -1)),
                Button("강하게", pygame.Rect(530, 430, 90, 44), partial(self._add_level, 1)),
            ]
        start = "풀기 시작" if self._puzzle_mode else "대국 시작"
        buttons.append(Button(start, pygame.Rect(260, 500, 360, 56), self._start))
        return buttons

    def square_rect(self, square: int) -> pygame.Rect:
        """칸이 화면에서 차지하는 자리. 선수의 끝줄(row 0)이 아래다."""
        assert self.session is not None
        geometry = self.session.game.geometry
        size = min(MAX_CELL, BOARD_SPAN // max(geometry.width, geometry.height))
        column, row = geometry.column_and_row(square)
        return pygame.Rect(
            BOARD_LEFT + column * size,
            BOARD_TOP + (geometry.height - 1 - row) * size,
            size,
            size,
        )

    def hand_slots(self) -> list[HandSlot]:
        """지금 화면에 있는 손패의 말. 그리기와 클릭이 같은 목록을 본다."""
        session = self.session
        if session is None:
            return []
        slots: list[HandSlot] = []
        for player, top in HAND_TOPS.items():
            hand = session.game.hand(session.position, player)
            for index, (kind, symbol) in enumerate(hand):
                left = PANEL_LEFT + index * (HAND_SLOT[0] + HAND_GAP)
                rect = pygame.Rect((left, top + HAND_TITLE), HAND_SLOT)
                slots.append(HandSlot(player, kind, symbol, rect))
        return slots

    def _origin(self, move: AnyGungiMove) -> pygame.Rect:
        """수가 떠나는 자리. 놓기는 둘 차례인 쪽의 손패다."""
        if not isinstance(move, GungiDrop):
            return self.square_rect(move.source)
        assert self.session is not None
        mover = self.session.position.player
        return next(s.rect for s in self.hand_slots() if (s.owner, s.kind) == (mover, move.kind))

    def _square_at(self, session: PlaySession, point: tuple[int, int]) -> int | None:
        squares = range(session.game.geometry.square_count)
        return next((s for s in squares if self.square_rect(s).collidepoint(point)), None)

    def result_text(self) -> str | None:
        """끝난 대국의 결과와 사유. 진행 중이면 `None` 이다."""
        if self.session is None:
            return None
        state = self.session.puzzle_state
        if state == "solved":
            return "성공!"
        outcome, reason = self.session.outcome, self.session.end_reason
        if outcome is None or reason is None:
            return None
        if state == "failed":
            return f"실패 ({END_REASON_NAMES[reason]})"
        result = "무승부" if outcome.winner is None else f"{PLAYER_NAMES[outcome.winner]} 승"
        return f"{result} ({END_REASON_NAMES[reason]})"

    # 그리기

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(BACKGROUND)
        if self.session is None:
            self._draw_setup(surface)
        else:
            self._draw_hands(surface, self.session)
            self._draw_board(surface, self.session)
            self._draw_standing(surface, self.session)
            self._draw_panel(surface, self.session)
        for button in self.buttons():
            self._draw_button(surface, button)

    def _draw_button(self, surface: pygame.Surface, button: Button) -> None:
        """떠 있는 버튼: 아래에 그림자를 깔고 면을 그 위로 올린다. 누르는 동안은 면이 그림자
        자리로 내려앉고 조금 어두워진다."""
        color = BUTTON_SELECTED if button.selected else BUTTON
        lift = 0 if button.pressed else BUTTON_LIFT
        if button.pressed:
            color = tuple(round(part * BUTTON_PRESSED_SHADE) for part in color)
        shadow = button.rect.move(0, BUTTON_LIFT)
        pygame.draw.rect(surface, BUTTON_SHADOW, shadow, border_radius=6)
        face = button.rect.move(0, BUTTON_LIFT - lift)
        pygame.draw.rect(surface, color, face, border_radius=6)
        self._write(surface, button.label, 20, TEXT, center=face.center)

    def _draw_setup(self, surface: pygame.Surface) -> None:
        self._write(surface, "군의 대국", 36, TEXT, topleft=(80, 50))
        rows = [("변형", 130), ("상대", 210)]
        title = self.puzzle_title()
        if title is not None:
            rows += [("급수", 290), ("문제", 370)]
            puzzle = self._tier_puzzles()[self._puzzle]
            self._write(surface, title, 20, TEXT, center=(405, 382))
            self._write(surface, f"{puzzle.moves_to_win}수 안에", 16, TEXT, center=(405, 404))
            if self._variant_levels():
                rows.append(("상대 Elo", 430))
                self._write(surface, self.opponent_name, 20, TEXT, center=(440, 452))
        elif self._vs_opponent:
            rows += [("내 선후", 290), ("AI 시드", 370)]
            self._write(surface, str(self.seed), 22, TEXT, center=(405, 392))
            if self._variant_levels():
                rows.append(("난이도", 430))
                self._write(surface, self.opponent_name, 20, TEXT, center=(440, 452))
        for label, top in rows:
            self._write(surface, label, 22, TEXT, midleft=(80, top + 22))

    def _draw_board(self, surface: pygame.Surface, session: PlaySession) -> None:
        geometry = session.game.geometry
        targets = session.targets
        peek_targets = session.peek_targets
        for square in range(geometry.square_count):
            rect = self.square_rect(square)
            color = CELL
            if square == session.choosing:
                color = CHOOSING
            elif square == session.selected:
                color = SELECTED
            elif square == session.peeked:
                color = PEEKED
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, CELL_BORDER, rect, 1)
            tower = session.game.tower(session.position, square)
            self._draw_tower(surface, tower, rect)
            mark = TARGET if square in targets else PEEK_TARGET if square in peek_targets else None
            if mark is not None:
                pygame.draw.rect(surface, mark, rect.inflate(-6, -6), 4, border_radius=8)
                if not tower:
                    pygame.draw.circle(surface, mark, rect.center, rect.width // 8)

        self._draw_preview(surface, session)

        self._draw_advice(surface)

        # 열·행 이름은 수 표기와 같은 곳에서 얻는다 — 로그의 표기와 어긋날 수 없다.
        for column in range(geometry.width):
            name = geometry.column_name(column)
            x = self.square_rect(geometry.square(column, 0)).centerx
            self._write(surface, name, 20, TEXT, center=(x, BOARD_TOP - 20))
        for row in range(geometry.height):
            name = geometry.row_name(row)
            y = self.square_rect(geometry.square(0, row)).centery
            self._write(surface, name, 20, TEXT, center=(BOARD_LEFT - 22, y))

    def _draw_hands(self, surface: pygame.Surface, session: PlaySession) -> None:
        """양쪽 손패: 남은 말을 하나씩, 칸 바탕과 개수 글자 없이(소유자 요청, 2026-12-03). 고른
        말은 노란 테두리를 두른다. 같은 종류가 여럿이면 어느 것을 골라도 같아 첫 번째에 두른다."""
        if not session.game.config.hand:
            return
        for player, top in HAND_TOPS.items():
            title = f"{PLAYER_NAMES[player]} 손패"
            self._write(surface, title, 18, TEXT, topleft=(PANEL_LEFT, top))
        marked = session.selected_hand
        for slot in self.hand_slots():
            if slot.owner is session.position.player and slot.kind is marked:
                pygame.draw.rect(surface, SELECTED, slot.rect, border_radius=10)
                marked = None
            self._draw_plate(surface, slot.owner, slot.symbol, slot.rect.inflate(-6, -6))

    def standing_ends(self) -> tuple[str, str]:
        """형세 막대의 (왼쪽, 오른쪽) 이름. 왼쪽이 사람(사람끼리면 선수) 쪽이다."""
        if self.session is not None and self.session.human is None:
            return "▲", "▽"
        return "나", "AI"

    def _draw_standing(self, surface: pygame.Surface, session: PlaySession) -> None:
        """판 아래에 형세 막대: 왼쪽부터 사람 쪽 몫을 채운다. 경계가 가운데 표시선에 있으면
        50:50 이다. 숫자는 적지 않는다."""
        standing = self.standing
        if standing is None:
            return
        left, right = self.standing_ends()
        bar = pygame.Rect(0, 0, STANDING_WIDTH, STANDING_HEIGHT)
        bar.midleft = (BOARD_LEFT + 40, STANDING_TOP)
        pygame.draw.rect(surface, STANDING_THEIRS, bar)
        mine = bar.copy()
        mine.width = round(bar.width * standing)
        pygame.draw.rect(surface, STANDING_MINE, mine)
        pygame.draw.rect(surface, CELL_BORDER, bar, 1)
        middle = bar.centerx
        pygame.draw.line(surface, TEXT, (middle, bar.top - 4), (middle, bar.bottom + 3), 2)
        self._write(surface, left, 20, TEXT, midright=(bar.left - 10, STANDING_TOP))
        self._write(surface, right, 20, TEXT, midleft=(bar.right + 10, STANDING_TOP))

    def _draw_advice(self, surface: pygame.Surface) -> None:
        """추천수: 순위 색의 반투명 화살표로 출발 칸에서 도착 칸을 잇고, 도착 칸 위쪽에 순위와
        확률의 배지를 단다. 낮은 순위부터 그려 1위가 위에 온다. 한 칸에 배지가 여럿이면 높은
        순위의 것만 단다."""
        advice = self.advice
        if not advice:
            return
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        for rank in reversed(range(len(advice))):
            move, _ = advice[rank]
            color = (*ADVICE_COLORS[rank], ADVICE_ARROW_ALPHA[rank])
            self._draw_arrow(layer, self._origin(move), self.square_rect(move.target), color)
        surface.blit(layer, (0, 0))
        badged: set[int] = set()
        for rank, (move, share) in enumerate(advice):
            if move.target in badged:
                continue
            badged.add(move.target)
            image = self._font(15).render(advice_badge(rank, move, share), True, BADGE_TEXT)
            badge = image.get_rect().inflate(12, 6)
            cell = self.square_rect(move.target)
            badge.midtop = (cell.centerx, cell.top + 3)
            pygame.draw.rect(surface, ADVICE_COLORS[rank], badge, border_radius=badge.height // 2)
            pygame.draw.rect(surface, BADGE_TEXT, badge, 1, border_radius=badge.height // 2)
            surface.blit(image, image.get_rect(center=badge.center))

    @staticmethod
    def _draw_arrow(
        layer: pygame.Surface,
        source: pygame.Rect,
        target: pygame.Rect,
        color: tuple[int, int, int, int],
    ) -> None:
        """`source` 칸 가운데에서 `target` 칸 쪽으로 화살표. 두 칸의 말을 가리지 않게 양 끝을
        칸 안쪽으로 줄인다."""
        start = pygame.Vector2(source.center)
        end = pygame.Vector2(target.center)
        direction = end - start
        if direction.length() == 0:
            return
        direction = direction.normalize()
        size = source.width
        start += direction * size * 0.08
        end -= direction * size * 0.08
        head = size * 0.3
        side = pygame.Vector2(-direction.y, direction.x) * head * 0.55
        neck = end - direction * head
        width = max(6, size // 8)
        pygame.draw.line(layer, color, start, neck, width)
        pygame.draw.polygon(layer, color, [end, neck + side, neck - side])

    def _draw_preview(self, surface: pygame.Surface, session: PlaySession) -> None:
        """마우스 미리보기: 도착 칸을 비우고 수를 둔 뒤의 탑을 반투명하게 그린다. 출발 칸은
        비우고 떠나는 말을 흐리게 남긴다. 놓기는 출발 칸이 없다."""
        move = self.preview_move
        after = self.preview
        if move is None or after is None:
            return
        game = session.game
        drawn: list[tuple[int, tuple[int, int, int], TowerView, int]] = []
        if not isinstance(move, GungiDrop):
            leaving = game.tower(session.position, move.source)
            drawn.append((move.source, SELECTED, leaving, LEAVING_ALPHA))
        drawn.append((move.target, CELL, game.tower(after, move.target), PREVIEW_ALPHA))
        for square, color, tower, alpha in drawn:
            rect = self.square_rect(square)
            pygame.draw.rect(surface, color, rect)
            pygame.draw.rect(surface, CELL_BORDER, rect, 1)
            ghost = pygame.Surface(rect.size, pygame.SRCALPHA)
            self._draw_tower(ghost, tower, ghost.get_rect())
            ghost.set_alpha(alpha)
            surface.blit(ghost, rect.topleft)
        target = self.square_rect(move.target)
        pygame.draw.rect(surface, TARGET, target.inflate(-6, -6), 4, border_radius=8)

    def _draw_tower(self, surface: pygame.Surface, tower: TowerView, cell: pygame.Rect) -> None:
        """위 말을 크게 위에, 아래 말을 작게 그 밑에 그린다."""
        if not tower:
            return
        inner = cell.inflate(-18, -18)
        if len(tower) == 1:
            plates = [(tower[0], pygame.Rect(inner.x, inner.y + inner.h // 5, inner.w, 0), 0.6)]
        else:
            plates = [
                (tower[1], pygame.Rect(inner.x, inner.y, inner.w, 0), 0.56),
                (tower[0], pygame.Rect(inner.x + inner.w // 8, 0, inner.w * 3 // 4, 0), 0.38),
            ]
        for index, ((owner, symbol), plate, share) in enumerate(plates):
            plate.height = int(inner.h * share)
            if index == 1:
                plate.bottom = inner.bottom
            self._draw_plate(surface, owner, symbol, plate)

    def _draw_plate(
        self, surface: pygame.Surface, owner: Player, symbol: str, plate: pygame.Rect
    ) -> None:
        """말 하나."""
        fill, ink = PIECE_COLORS[owner]
        pygame.draw.rect(surface, fill, plate, border_radius=8)
        pygame.draw.rect(surface, CELL_BORDER, plate, 2, border_radius=8)
        size = max(14, plate.height * 3 // 5)
        self._write(surface, owner.value + symbol, size, ink, center=plate.center)

    def _draw_panel(self, surface: pygame.Surface, session: PlaySession) -> None:
        def line(text: str, top: int, size: int = 22) -> None:
            self._write(surface, text, size, TEXT, topleft=(PANEL_LEFT, top))

        # 묘수풀이면 맨 위에 문제를 적고 나머지를 그 아래로 내린다.
        top = 80
        title = self.puzzle_title()
        if title is not None and self._session_puzzle is not None:
            puzzle = self._book_puzzle(*self._session_puzzle)
            line(f"{title} · {puzzle.moves_to_win}수 안에 이기기", 72, 18)
            top = 100
        result = self.result_text()
        if result is None:
            who = ""
            if self._vs_opponent:
                who = f" ({self.opponent_name})" if session.opponent_to_move else " (나)"
            line(f"차례: {PLAYER_NAMES[session.position.player]}{who}", top)
            if self._session_puzzle is None:
                line(f"{session.position.ply + 1} 수째", top + 32)
            else:
                line(self._moves_text(session), top + 32)
        elif self._session_puzzle is not None:
            line(result, top)
            line(self._moves_text(session), top + 32)
        else:
            line("대국 종료", top)
            line(result, top + 32)
            line(f"{session.position.ply} 수", top + 64)
        if session.choosing is not None:
            line("잡을까, 쌓을까?", 172, 18)
        if self.hopeless:
            line(HOPELESS_TEXT, ADVICE_TOP, 18)
        if self.advice:
            line("AI 추천수", ADVICE_TOP, 18)
            for rank, (move, share) in enumerate(self.advice):
                text = session.game.render_log_move(session.position, move)
                top = ADVICE_TOP + (rank + 1) * ADVICE_LINE
                label = f"{RANK_MARKS[rank]} {text}  {share:.0%}"
                self._write(surface, label, 18, ADVICE_COLORS[rank], topleft=(PANEL_LEFT, top))

    def _font(self, size: int) -> pygame.font.Font:
        if size not in self._fonts:
            self._fonts[size] = pygame.font.SysFont(FONT_NAMES, size)
        return self._fonts[size]

    def _write(
        self,
        surface: pygame.Surface,
        text: str,
        size: int,
        color: tuple[int, int, int],
        **anchor: tuple[int, int],
    ) -> None:
        image = self._font(size).render(text, True, color)
        surface.blit(image, image.get_rect(**anchor))


def advice_badge(rank: int, move: AnyGungiMove, share: float) -> str:
    """추천수 배지의 글: 순위와 확률. 쌓는 수는 잡는 수와 도착 칸이 같아 보여 "쌓기" 를 붙인다."""
    badge = f"{RANK_MARKS[rank]} {share:.0%}"
    return f"{badge} 쌓기" if is_stack(move) else badge


def _evaluate(
    advisor: Advisor,
    session: PlaySession,
    position: GungiPosition,
    stop: threading.Event,
    receive: Callable[[_Evaluation], None],
) -> None:
    """`background` 에서 돈다. 단계마다 결과를 넘기고, `stop` 이 서면 다음 단계를 하지 않는다."""
    for ranked, value in advisor(position):
        receive(_Evaluation(session, position, tuple(ranked), value))
        if stop.is_set():
            return


def run(app: App) -> None:
    """창을 열고 닫힐 때까지 돈다."""
    pygame.init()
    try:
        window = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("gungi-zero")
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    app.mouse_down(event.pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    app.mouse_up(event.pos)
                elif event.type == pygame.MOUSEMOTION:
                    app.hover(event.pos)
                elif event.type == pygame.KEYDOWN:
                    app.key(event.key, event.unicode)
            app.tick(pygame.time.get_ticks())
            app.draw(window)
            pygame.display.flip()
            clock.tick(FRAMES_PER_SECOND)
    finally:
        app.close()
        pygame.quit()
