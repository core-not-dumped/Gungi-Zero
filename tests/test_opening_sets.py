"""미니와 미들 군의의 시험 시작 판과 연습 시작 판 (ADR-0010, 0013).

묶음을 뽑는 데 미니 군의 룰 엔진으로 20초 안팎이 걸린다.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from eval.openings import balanced_openings, forced_result
from games.mini_gungi import Gungi
from games.nano_gungi import NANO_GUNGI
from scripts import draw_openings
from scripts.shared import openings
from scripts.shared.hyperparameters import OPENING_PLIES, OPENING_SEED
from scripts.shared.openings import (
    MIDDLE_OPENING_DEPTH,
    MINI_OPENING_DEPTH,
    OPENING_SET_GAMES,
    OPENING_SETS,
    PRACTICE_OPENINGS,
    TEST_OPENINGS,
    OpeningSet,
    opening_set,
    openings_fingerprint,
    openings_for,
)
from scripts.shared.setups import SETUPS

MINI = SETUPS["mini-gungi"]
MIDDLE = SETUPS["middle-gungi"]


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


# --- 저장한 시작 판 (ADR-0013) -------------------------------------------------------------------


def test_the_middle_sets_do_not_share_a_board() -> None:
    game = MIDDLE.game
    boards = {
        name: {game.board_key(position) for position in opening_set(MIDDLE, name)}
        for name in OPENING_SETS
    }

    assert (len(boards[TEST_OPENINGS]), len(boards[PRACTICE_OPENINGS])) == (100, 50)
    assert not boards[TEST_OPENINGS] & boards[PRACTICE_OPENINGS]


def test_the_middle_openings_are_unfinished_and_a_few_moves_in() -> None:
    game = MIDDLE.game
    for name in OPENING_SETS:
        for position in opening_set(MIDDLE, name):
            assert game.outcome(position) is None
            assert OPENING_PLIES[0] <= position.ply <= OPENING_PLIES[1]
            # 5수까지의 검사는 뽑을 때 했다. 여기서는 빠른 깊이만 본다.
            assert forced_result(game, position, 2) == 0


@pytest.mark.from_scratch
def test_the_first_middle_openings_are_drawn_again_the_same() -> None:
    again = balanced_openings(
        MIDDLE.game, 5, plies=OPENING_PLIES, depth=MIDDLE_OPENING_DEPTH, seed=OPENING_SEED
    )

    assert openings_for(MIDDLE, 5).positions == list(again)


def test_drawing_with_workers_gives_the_balanced_openings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """프로세스를 나눠 검사해도 하나씩 뽑은 시작 판과 같고, 저장한 수순을 두면 같은 국면이다."""
    game = Gungi(NANO_GUNGI)
    path = tmp_path / "openings.json"
    sets = {
        TEST_OPENINGS: OpeningSet(0, 4, "", depth=3, stored=path),
        PRACTICE_OPENINGS: OpeningSet(1, 3, "", depth=3, stored=path),
    }
    monkeypatch.setitem(OPENING_SET_GAMES, "nano-gungi", sets)
    monkeypatch.setattr(draw_openings, "GAMES", ("nano-gungi",))
    monkeypatch.setattr(openings, "_drawn", {})

    assert draw_openings.main(["--game", "nano-gungi", "--workers", "2"]) == 0

    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    test = balanced_openings(game, 4, plies=OPENING_PLIES, depth=3, seed=0)
    keys = [game.board_key(position) for position in test]
    practice = balanced_openings(game, 3, plies=OPENING_PLIES, depth=3, seed=1, exclude=keys)
    for record, (name, expected) in zip(
        records, {TEST_OPENINGS: test, PRACTICE_OPENINGS: practice}.items(), strict=True
    ):
        assert record["fingerprint"] == openings_fingerprint(game, expected)
        sets[name] = replace(sets[name], fingerprint=record["fingerprint"])
        assert opening_set(SETUPS["nano-gungi"], name) == expected
