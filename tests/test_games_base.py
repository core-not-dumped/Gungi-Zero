"""`games.base` 자체의 작은 규칙들과, 틱택토가 프로토콜에 구조적으로 맞는지의 타입 수준 확인."""

import subprocess
import sys
from pathlib import Path

import pytest

from games.base import BoardOutcomeGame, Game, Outcome, Player
from games.mini_gungi import MARSHAL_ONLY, AnyGungiMove, Gungi, GungiPosition
from games.tictactoe import TicTacToe, TicTacToeMove, TicTacToePosition

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_tictactoe_satisfies_the_game_protocol() -> None:
    """pyright 가 검사하는 쪽이 본문이다 — `Game` 은 구조적 프로토콜이라 상속이 없다."""
    game: Game[TicTacToePosition, TicTacToeMove] = TicTacToe()
    assert game.action_space_size == 9


def test_gungi_satisfies_the_game_protocol() -> None:
    game: Game[GungiPosition, AnyGungiMove] = Gungi(MARSHAL_ONLY)
    assert game.action_space_size == 1250


def test_both_games_can_say_how_the_board_alone_ends_them() -> None:
    """선택적 프로토콜이다. 역시 pyright 가 검사하는 쪽이 본문이다."""
    tictactoe: BoardOutcomeGame[TicTacToePosition, TicTacToeMove] = TicTacToe()
    gungi: BoardOutcomeGame[GungiPosition, AnyGungiMove] = Gungi(MARSHAL_ONLY)
    assert tictactoe.board_outcome(tictactoe.initial_position()) is None
    assert gungi.board_outcome(gungi.initial_position()) is None


def test_the_game_protocol_does_not_require_a_board_outcome() -> None:
    assert not hasattr(Game, "board_outcome")


@pytest.mark.parametrize("player", list(Player))
def test_the_opponent_of_the_opponent_is_the_player(player: Player) -> None:
    assert player.opponent.opponent is player
    assert player.opponent is not player


@pytest.mark.parametrize("player", list(Player))
def test_the_winner_of_a_win_is_the_player_it_was_made_for(player: Player) -> None:
    assert Outcome.win_for(player).winner is player
    assert Outcome.win_for(player) is not Outcome.win_for(player.opponent)


def test_a_draw_has_no_winner() -> None:
    assert Outcome.DRAW.winner is None


def test_the_game_protocol_has_no_undo() -> None:
    """`Position` 이 불변이라 되돌리기가 필요 없다. 가변 구현은 별개 클래스로 온다 (CLAUDE.md)."""
    assert not hasattr(Game, "undo")


def test_the_game_holds_no_state() -> None:
    game = TicTacToe()
    game.legal_moves(game.initial_position())
    assert vars(game) == {}


def test_nothing_in_games_or_ai_pulls_in_torch() -> None:
    """경계를 넘는 표현은 ndarray 다 (ADR-0001). 의존 방향은 `test_import_boundaries.py` 가 본다."""
    # `sys.modules` 는 프로세스 전역이다. 다른 테스트가 import 한 torch 가 보이지 않게 새로 띄운다.
    script = (
        "import sys, ai.random_play, games.mini_gungi, games.tictactoe\n"
        "sys.exit('torch was imported' if 'torch' in sys.modules else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
