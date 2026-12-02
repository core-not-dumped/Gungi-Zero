"""자가 대국의 시작 국면을 고르는 규칙 (ADR-0007)."""

import random
from collections import Counter

import pytest

from games.mini_gungi import Gungi
from scripts.shared import self_play_starts
from scripts.shared.self_play_starts import mixed_starts
from tests.solver_helpers import SMALL_NANO, shortest_path_positions

GAME = Gungi(SMALL_NANO)


def unfinished() -> list:
    return [p for p in shortest_path_positions(GAME) if GAME.outcome(p) is None]


def draw(initial_fraction: float, times: int, seed: int = 0) -> list:
    choose = mixed_starts(GAME, initial_fraction=initial_fraction)
    rng = random.Random(seed)
    return [choose(rng) for _ in range(times)]


def test_the_initial_position_gets_its_share() -> None:
    chosen = draw(0.25, 4000)

    share = sum(position == GAME.initial_position() for position in chosen) / len(chosen)
    assert 0.23 < share < 0.27


def test_the_others_are_unfinished_states_with_their_shortest_paths() -> None:
    candidates = set(unfinished())

    chosen = draw(0.0, 2000)

    # 경로와 `ply` 까지 같은 국면이다. 반복과 수 제한이 이어진다.
    assert set(chosen) <= candidates
    assert any(position.ply > 1 for position in chosen)


def test_every_state_is_about_as_likely() -> None:
    candidates = unfinished()
    times = 50 * len(candidates)

    counts = Counter(GAME.board_key(position) for position in draw(0.0, times))

    assert len(counts) == len(candidates)
    assert max(counts.values()) < 100


def test_the_same_random_state_gives_the_same_starts() -> None:
    assert draw(0.25, 50, seed=3) == draw(0.25, 50, seed=3)
    assert draw(0.25, 50, seed=3) != draw(0.25, 50, seed=4)


def test_the_states_are_walked_once_for_the_same_game(monkeypatch: pytest.MonkeyPatch) -> None:
    game = Gungi(SMALL_NANO)
    walks = []
    original = self_play_starts.reachable_positions

    def counting(walked):
        walks.append(walked)
        return original(walked)

    monkeypatch.setattr(self_play_starts, "reachable_positions", counting)

    first = mixed_starts(game, initial_fraction=0.0)
    second = mixed_starts(game, initial_fraction=0.5)

    assert len(walks) == 1
    assert first(random.Random(1)) == mixed_starts(game, initial_fraction=0.0)(random.Random(1))
    assert second(random.Random(1)) is not None


def test_random_walk_starts_mix_the_initial_position_with_short_walks() -> None:
    from games.tictactoe import TicTacToe
    from scripts.shared.self_play_starts import random_walk_starts

    game = TicTacToe()
    choose = random_walk_starts(game, initial_fraction=0.25, plies=(0, 3))
    rng = random.Random(0)
    starts = [choose(rng) for _ in range(400)]

    assert all(game.outcome(position) is None for position in starts)
    assert {position.ply for position in starts} == {0, 1, 2, 3}
    initial = sum(position == game.initial_position() for position in starts)
    # 25% 는 초기 국면이고, 걸은 판 가운데 0수인 것도 초기 국면이다.
    assert 100 < initial < 200


def test_random_walk_starts_redraw_excluded_boards() -> None:
    from games.tictactoe import TicTacToe
    from scripts.shared.self_play_starts import random_walk_starts

    game = TicTacToe()
    start = game.initial_position()
    first_moves = [game.apply_move(start, move) for move in game.legal_moves(start)]
    excluded = {game.board_key(position) for position in first_moves[1:]}
    choose = random_walk_starts(game, initial_fraction=0.0, plies=(1, 1), exclude=excluded)
    rng = random.Random(0)

    assert {game.board_key(choose(rng)) for _ in range(50)} == {game.board_key(first_moves[0])}


def test_gumbel_on_mini_mixes_its_starts_and_puct_does_not() -> None:
    from scripts.shared.hyperparameters import MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION
    from scripts.shared.setups import SETUPS, with_method

    mini = SETUPS["mini-gungi"]
    gumbel = with_method(mini, "gumbel")

    assert (mini.initial_start_fraction, mini.start_walk_plies) == (1.0, None)
    assert gumbel.initial_start_fraction == MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION < 1.0
    assert gumbel.start_walk_plies == (0, 8)
    # 나노와 틱택토의 시작 규칙은 방식으로 바뀌지 않는다.
    for name in ("nano-gungi", "tictactoe"):
        setup = SETUPS[name]
        assert with_method(setup, "gumbel").initial_start_fraction == setup.initial_start_fraction


def test_the_mini_gumbel_starts_avoid_the_test_openings() -> None:
    from scripts.shared.openings import TEST_OPENINGS, opening_set
    from scripts.shared.self_play_starts import self_play_start
    from scripts.shared.setups import SETUPS, with_method

    setup = with_method(SETUPS["mini-gungi"], "gumbel")
    choose = self_play_start(setup)
    assert choose is not None
    tests = {setup.game.board_key(position) for position in opening_set(setup, TEST_OPENINGS)}
    rng = random.Random(0)

    starts = [choose(rng) for _ in range(300)]

    assert not {setup.game.board_key(position) for position in starts} & tests
    assert max(position.ply for position in starts) <= 8
