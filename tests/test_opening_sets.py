"""미니 군의의 시험 시작 판과 연습 시작 판 (ADR-0010).

묶음을 뽑는 데 미니 군의 룰 엔진으로 20초 안팎이 걸린다.
"""

from dataclasses import replace

import pytest

from eval.openings import balanced_openings, forced_result
from scripts.shared import openings
from scripts.shared.hyperparameters import OPENING_PLIES, OPENING_SEED
from scripts.shared.openings import (
    MINI_OPENING_DEPTH,
    OPENING_SET_GAMES,
    PRACTICE_OPENINGS,
    TEST_OPENINGS,
    opening_set,
    openings_for,
)
from scripts.shared.setups import SETUPS

MINI = SETUPS["mini-gungi"]


def keys(positions) -> set:
    return {MINI.game.board_key(position) for position in positions}


def test_the_two_sets_do_not_share_a_board() -> None:
    test = opening_set(MINI, TEST_OPENINGS)
    practice = opening_set(MINI, PRACTICE_OPENINGS)

    assert (len(test), len(practice)) == (100, 50)
    assert len(keys(test)) == 100
    assert len(keys(practice)) == 50
    assert not keys(test) & keys(practice)


def test_the_fingerprints_are_the_values_in_the_adr() -> None:
    sets = OPENING_SET_GAMES["mini-gungi"]

    assert sets[TEST_OPENINGS].fingerprint.startswith("a6525e7a")
    assert sets[PRACTICE_OPENINGS].fingerprint.startswith("4986c9ff")
    for name in (TEST_OPENINGS, PRACTICE_OPENINGS):
        chosen = openings_for(MINI, len(opening_set(MINI, name)), opening_set_name=name)
        assert chosen.fingerprint == sets[name].fingerprint


def test_the_first_test_openings_are_balanced_openings_with_the_mini_depth() -> None:
    """`--openings N` 은 묶음의 앞 N 개다. 같은 시드로 같은 순서로 찾으므로 N 개를 따로 뽑은 것과
    같다."""
    before = balanced_openings(
        MINI.game, 20, plies=OPENING_PLIES, depth=MINI_OPENING_DEPTH, seed=OPENING_SEED
    )

    chosen = openings_for(MINI, 20)

    assert chosen.positions == list(before)
    assert all(forced_result(MINI.game, position, 5) == 0 for position in chosen.positions)


def test_a_different_fingerprint_stops_before_grading(monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = {
        name: replace(value, fingerprint="0" * 64)
        for name, value in OPENING_SET_GAMES["mini-gungi"].items()
    }
    monkeypatch.setitem(OPENING_SET_GAMES, "mini-gungi", wrong)
    monkeypatch.setattr(openings, "_drawn", {})

    with pytest.raises(ValueError, match="지문"):
        openings_for(MINI, 5)


def test_other_games_have_no_practice_openings() -> None:
    with pytest.raises(ValueError, match="연습 시작 판"):
        openings_for(SETUPS["tictactoe"], 5, opening_set_name=PRACTICE_OPENINGS)


def test_more_openings_than_the_set_holds_are_refused() -> None:
    with pytest.raises(ValueError, match="50개"):
        openings_for(MINI, 51, opening_set_name=PRACTICE_OPENINGS)
