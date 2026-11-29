"""묘수풀이: 풀이에서 반드시 이기는 판을 뽑아 저장하고 되살린다."""

import math
import random
from functools import partial
from pathlib import Path

import pytest

from eval.solver import Solution, Verdict, solve
from games.mini_gungi import Gungi
from scripts import make_puzzles
from scripts.shared.puzzles import (
    MIN_DIFFICULTY,
    MIN_MOVES_TO_WIN,
    Puzzle,
    PuzzleSet,
    _spread_over_lengths,
    difficulty,
    find_puzzles,
    load_puzzles,
    replay,
    save_puzzles,
    theoretical_winner,
    winning_moves,
)
from tests.solver_helpers import SMALL_NANO

TIERS = ("쉬운", "어려운")


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(Gungi(SMALL_NANO), move_limit=SMALL_NANO.move_limit)


def test_every_puzzle_is_a_win_for_the_side_to_move(small: Solution) -> None:
    puzzles = find_puzzles(small, per_tier=5, tiers=TIERS)

    assert puzzles
    for puzzle in puzzles:
        position = replay(small.game, puzzle)
        value = small.value(position)
        assert value.verdict is Verdict.WIN
        assert value.dtm is not None
        assert (value.dtm + 1) // 2 == puzzle.moves_to_win
        # 아무 수나 두어도 이기는 판은 문제가 아니다.
        assert len(winning_moves(small, position)) < len(small.game.legal_moves(position))


def test_harder_tiers_hold_harder_puzzles(small: Solution) -> None:
    puzzles = find_puzzles(small, per_tier=5, tiers=TIERS)
    easy = [p.difficulty for p in puzzles if p.tier == "쉬운"]
    hard = [p.difficulty for p in puzzles if p.tier == "어려운"]

    assert easy and hard
    assert max(easy) <= min(hard)
    # 급수 안에서는 쉬운 판이 앞이다.
    assert easy == sorted(easy) and hard == sorted(hard)


def test_puzzles_need_at_least_two_moves_and_some_searching(small: Solution) -> None:
    for puzzle in find_puzzles(small, per_tier=5, tiers=TIERS):
        assert puzzle.moves_to_win >= MIN_MOVES_TO_WIN
        assert puzzle.difficulty >= MIN_DIFFICULTY


def test_the_difficulty_counts_how_rare_the_winning_moves_are(
    small: Solution,
) -> None:
    [puzzle, *_] = find_puzzles(small, per_tier=1, tiers=TIERS)
    position = replay(small.game, puzzle)
    legal = len(small.game.legal_moves(position))
    winning = len(winning_moves(small, position))

    # 첫 차례 하나만으로도 이만큼은 된다.
    assert difficulty(small, position) >= math.log2(legal / winning)


def test_a_tier_mixes_puzzles_of_different_lengths() -> None:
    def puzzle(length: int, score: float) -> Puzzle:
        return Puzzle("", (length, int(score * 10)), length, score)

    band = [puzzle(2, 1.0 + i / 10) for i in range(6)] + [puzzle(5, 1.5), puzzle(7, 1.6)]

    chosen = _spread_over_lengths(band, 3, random.Random(0))

    assert sorted(p.moves_to_win for p in chosen) == [2, 5, 7]


def test_the_same_seed_picks_the_same_puzzles(small: Solution) -> None:
    assert find_puzzles(small, per_tier=3, tiers=TIERS) == find_puzzles(
        small, per_tier=3, tiers=TIERS
    )


def test_the_theoretical_winner_follows_the_side_to_move(small: Solution) -> None:
    [puzzle, *_] = find_puzzles(small, per_tier=1, tiers=TIERS)
    position = replay(small.game, puzzle)
    mover = position.player

    assert theoretical_winner(small, position) is mover
    for move in winning_moves(small, position):
        assert theoretical_winner(small, small.game.apply_move(position, move)) is mover


def test_puzzles_survive_saving_and_loading(small: Solution, tmp_path: Path) -> None:
    puzzles = PuzzleSet("nano-gungi", tuple(find_puzzles(small, per_tier=2, tiers=TIERS)))
    path = tmp_path / "sub" / "puzzles.json"

    save_puzzles(puzzles, path)

    assert load_puzzles(path) == puzzles


def test_a_line_that_is_not_legal_is_refused(small: Solution) -> None:
    [puzzle, *_] = find_puzzles(small, per_tier=1, tiers=TIERS)
    game = small.game
    illegal = next(
        index
        for index in range(game.action_space_size)
        if game.move_from_action_index(index) not in game.legal_moves(game.initial_position())
    )

    with pytest.raises(ValueError):
        replay(game, type(puzzle)(puzzle.tier, (illegal,), 1, 0))


def test_the_command_saves_puzzles_from_a_solution(
    small: Solution, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(make_puzzles, "load_solution_of", lambda setup, path: small)
    monkeypatch.setattr(make_puzzles, "find_puzzles", partial(find_puzzles, tiers=TIERS))
    output = tmp_path / "puzzles.json"

    assert make_puzzles.main(["--per-tier", "2", "--output", str(output)]) == 0

    assert load_puzzles(output).puzzles
