"""풀지 못하는 게임의 시작 판."""

import random

import pytest

from eval.openings import balanced_openings, forced_result
from games.base import Game, MoveT, PositionT
from games.mini_gungi import MINI_GUNGI, Gungi
from games.tictactoe import TicTacToe

GAME = TicTacToe()


def after(*moves: str):
    position = GAME.initial_position()
    for move in moves:
        position = GAME.apply_move(position, GAME.parse_move(move))
    return position


def move_names() -> list[str]:
    return [GAME.render_move(move) for move in GAME.legal_moves(GAME.initial_position())]


def test_a_win_in_one_is_found_at_depth_one() -> None:
    a1, a2, _, b1, b2, *_ = move_names()
    position = after(a1, b1, a2, b2)

    assert forced_result(GAME, position, 1) == 1


def test_a_loss_that_cannot_be_avoided_needs_depth_two() -> None:
    names = move_names()
    # 선수가 두 줄을 동시에 위협한다. 후수는 하나만 막는다.
    position = after(names[0], names[1], names[4], names[8], names[3])

    assert forced_result(GAME, position, 1) == 0
    assert forced_result(GAME, position, 2) == -1


def test_the_start_has_no_forced_result() -> None:
    assert forced_result(GAME, GAME.initial_position(), 3) == 0


def test_openings_are_distinct_unfinished_and_not_decided_within_the_depth() -> None:
    openings = balanced_openings(GAME, 10, plies=(1, 4), depth=3, seed=0)

    assert len({GAME.board_key(position) for position in openings}) == 10
    assert all(GAME.outcome(position) is None for position in openings)
    assert all(1 <= position.ply <= 4 for position in openings)
    assert all(forced_result(GAME, position, 3) == 0 for position in openings)


def test_the_same_seed_gives_the_same_openings() -> None:
    first = balanced_openings(GAME, 5, plies=(2, 4), depth=2, seed=3)

    assert first == balanced_openings(GAME, 5, plies=(2, 4), depth=2, seed=3)


def test_more_openings_than_the_game_has_is_refused() -> None:
    # 첫 수는 아홉 가지뿐이다.
    with pytest.raises(ValueError, match="시작 판"):
        balanced_openings(GAME, 10, plies=(1, 1), depth=1, seed=0)


def test_excluded_board_keys_are_drawn_again() -> None:
    first = balanced_openings(GAME, 5, plies=(2, 4), depth=2, seed=3)
    exclude = [GAME.board_key(position) for position in first]

    again = balanced_openings(GAME, 5, plies=(2, 4), depth=2, seed=3, exclude=exclude)

    assert not {GAME.board_key(position) for position in again} & set(exclude)


def full_result(game, position, depth: int) -> int:
    """가지치기 없는 기준."""
    outcome = game.outcome(position)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return 1 if outcome.winner is position.player else -1
    if depth == 0:
        return 0
    return max(
        -full_result(game, game.apply_move(position, m), depth - 1)
        for m in game.legal_moves(position)
    )


def check_pruning_along_a_random_walk(game: Game[PositionT, MoveT], depth: int, seed: int) -> None:
    rng = random.Random(seed)
    position = game.initial_position()
    for _ in range(rng.randint(1, 6)):
        if game.outcome(position) is not None:
            break
        position = game.apply_move(position, rng.choice(game.legal_moves(position)))
        assert forced_result(game, position, depth) == full_result(game, position, depth)


@pytest.mark.parametrize("seed", range(5))
def test_pruning_gives_the_full_result(seed: int) -> None:
    check_pruning_along_a_random_walk(GAME, 4, seed)
    check_pruning_along_a_random_walk(Gungi(MINI_GUNGI), 2, seed)
