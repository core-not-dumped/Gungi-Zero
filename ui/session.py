"""대국 화면의 상태. 칸 클릭을 수로 바꾼다. pygame 을 모른다.

합법수·수 두기·결과는 전부 `Gungi` 에 묻는다. 여기는 고른 칸이나 손패만 기억한다.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from games.base import Outcome, Player
from games.mini_gungi import (
    AnyGungiMove,
    EndReason,
    Gungi,
    GungiDrop,
    GungiMove,
    GungiPosition,
    PieceType,
)

# 사람이 아닌 상대. 자기 차례의 국면을 받아 수를 고른다.
Opponent = Callable[[GungiPosition], AnyGungiMove]


class PlaySession:
    """대국 한 판. `opponent` 가 없으면 사람끼리 둔다.

    `puzzle` 이면 묘수풀이다. 사람은 시작 국면에서 둘 차례인 쪽이고, 이론상 이기는 판에서
    시작한다. 끝까지 두어 이기면 성공, 비기거나 지면 실패다.
    """

    def __init__(
        self,
        game: Gungi,
        opponent: Opponent | None = None,
        opponent_player: Player | None = None,
        position: GungiPosition | None = None,
        puzzle: bool = False,
    ) -> None:
        if (opponent is None) != (opponent_player is None):
            raise ValueError("상대와 상대의 선후는 함께 정한다")
        self.game = game
        self.position = game.initial_position() if position is None else position
        self.log: list[str] = []
        self.selected: int | None = None
        self.selected_hand: PieceType | None = None
        """놓으려고 고른 손패의 종류. `selected` 와 함께 고르지 않는다."""
        self.choosing: int | None = None
        """잡기와 쌓기 중에 골라야 하는 도착 칸. 고를 것이 없으면 `None` 이다."""
        self.peeked: int | None = None
        """갈 칸을 보려고 누른 상대 말(지금 둘 차례가 아닌 쪽)의 칸. 없으면 `None` 이다."""
        self._opponent = opponent
        self._opponent_player = opponent_player
        self._puzzle = puzzle
        if puzzle and opponent_player is not self.position.player.opponent:
            raise ValueError("묘수풀이에서 사람은 시작 국면에서 둘 차례인 쪽이다")
        self._start_ply = self.position.ply

    @property
    def outcome(self) -> Outcome | None:
        return self.game.outcome(self.position)

    @property
    def end_reason(self) -> EndReason | None:
        return self.game.end_reason(self.position)

    @property
    def opponent_to_move(self) -> bool:
        return self.outcome is None and self.position.player is self._opponent_player

    @property
    def puzzle_state(self) -> Literal["solving", "solved", "failed"] | None:
        """묘수풀이의 진행. 묘수풀이가 아니면 `None` 이다."""
        if not self._puzzle:
            return None
        outcome = self.outcome
        if outcome is None:
            return "solving"
        return "solved" if outcome.winner is self.human else "failed"

    @property
    def human_moves(self) -> int:
        """시작 국면에서 둘 차례였던 쪽이 그 뒤로 둔 수. 묘수풀이에서 사람이 둔 수다."""
        return (self.position.ply - self._start_ply + 1) // 2

    @property
    def human(self) -> Player | None:
        """상대가 있으면 사람의 선후, 사람끼리면 `None` 이다."""
        return None if self._opponent_player is None else self._opponent_player.opponent

    @property
    def targets(self) -> frozenset[int]:
        """고른 말이 갈 수 있는 칸, 손패를 골랐으면 놓을 수 있는 칸."""
        return frozenset(move.target for move in self.selected_moves)

    @property
    def selected_moves(self) -> tuple[AnyGungiMove, ...]:
        """고른 말이나 손패로 둘 수 있는 수."""
        moves = self.game.legal_moves(self.position)
        return tuple(move for move in moves if self._uses_selected(move))

    def _uses_selected(self, move: AnyGungiMove) -> bool:
        if isinstance(move, GungiDrop):
            return move.kind is self.selected_hand
        return move.source == self.selected

    @property
    def peek_targets(self) -> frozenset[int]:
        """누른 상대 말이 그쪽 차례라면 갈 수 있는 칸 (`Gungi.piece_moves`)."""
        if self.peeked is None:
            return frozenset()
        return frozenset(move.target for move in self.game.piece_moves(self.position, self.peeked))

    def _is_opponents_piece(self, square: int | None) -> bool:
        """`square` 의 맨 위 말이 지금 둘 차례가 아닌 쪽의 것인가."""
        if square is None:
            return False
        tower = self.game.tower(self.position, square)
        return bool(tower) and tower[-1][0] is not self.position.player

    def click(self, square: int | None) -> None:
        """사람이 칸을 눌렀다. 판 밖이면 `None` 이다."""
        if self.opponent_to_move:
            return
        if self.choosing is not None:
            self._release()
            return
        candidates = [move for move in self.selected_moves if move.target == square]
        if len(candidates) > 1:
            self.choosing = square
        elif candidates:
            self._play(candidates[0])
        elif square is not None and square != self.selected and self._can_move(square):
            self._release()
            self.selected = square
        elif square != self.peeked and self._is_opponents_piece(square):
            self._release()
            self.peeked = square
        else:
            self._release()

    def _can_move(self, square: int) -> bool:
        """둘 차례인 쪽이 `square` 의 말을 옮길 수 있는가."""
        moves = self.game.legal_moves(self.position)
        return any(isinstance(move, GungiMove) and move.source == square for move in moves)

    def click_hand(self, player: Player, kind: PieceType) -> None:
        """사람이 `player` 의 손패에서 `kind` 를 눌렀다. 지금 놓을 수 있으면 고르고, 이미 고른
        것이거나 놓을 수 없으면 고른 것을 푼다."""
        if self.opponent_to_move:
            return
        picked = player is self.position.player and kind is not self.selected_hand
        self._release()
        moves = self.game.legal_moves(self.position)
        if picked and any(isinstance(move, GungiDrop) and move.kind is kind for move in moves):
            self.selected_hand = kind

    def choose(self, *, stack: bool) -> None:
        """`choosing` 칸에서 잡기(`stack=False`)나 쌓기를 고른다."""
        if self.selected is None or self.choosing is None:
            return
        self._play(GungiMove(self.selected, self.choosing, stack))

    def play_opponent(self) -> None:
        """상대의 차례면 상대가 한 수 둔다."""
        if self._opponent is not None and self.opponent_to_move:
            self._play(self._opponent(self.position))

    def _play(self, move: AnyGungiMove) -> None:
        text = self.game.render_log_move(self.position, move)
        entry = f"{self.position.ply + 1}. {self.position.player.value} {text}"
        self.position = self.game.apply_move(self.position, move)
        self.log.append(entry)
        self._release()

    def _release(self) -> None:
        self.selected = None
        self.selected_hand = None
        self.choosing = None
        self.peeked = None
