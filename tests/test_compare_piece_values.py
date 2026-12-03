"""말 가치표 후보의 리그 (ADR-0010). 시작 판은 초기 국면에서 한 수를 둔 판으로 바꾼다."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import compare_piece_values
from scripts.shared.material import (
    GAME_PIECE_VALUE_CANDIDATES,
    GAME_PIECE_VALUES,
    PIECE_VALUE_CANDIDATES,
    PIECE_VALUES,
)
from scripts.shared.openings import Openings


def few_openings(setup: Any, count: int, solution: Path | None = None, **options: Any) -> Openings:
    assert options["opening_set_name"] == "practice"
    game = setup.game
    start = game.initial_position()
    moves = game.legal_moves(start)[:count]
    return Openings([game.apply_move(start, move) for move in moves], "practice_openings", "abc")


def test_the_draft_is_the_first_candidate_and_the_league_choice_is_in_use() -> None:
    assert next(iter(PIECE_VALUE_CANDIDATES)) == "1-3-5"
    assert PIECE_VALUE_CANDIDATES["1-3-6"] == PIECE_VALUES


def test_the_most_points_win_and_ties_keep_the_draft_then_the_earlier() -> None:
    order = ["1-3-5", "1-2-4", "1-3-6"]

    def choose(*points: int) -> str:
        return compare_piece_values.choose(dict(zip(order, points, strict=True)), order, "1-3-5")

    assert choose(10, 12, 8) == "1-2-4"
    assert choose(12, 12, 8) == "1-3-5"
    assert choose(8, 12, 12) == "1-2-4"


def test_every_pair_plays_both_seats_and_the_points_add_up(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare_piece_values, "openings_for", few_openings)

    arguments = ["--depths", "1", "--openings", "2", "--candidates", "1-3-5", "1-2-4", "1-4-7"]
    assert compare_piece_values.main(arguments) == 0

    *matches, summary = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert len(matches) == 3
    assert all(m["wins"] + m["draws"] + m["losses"] == 4 for m in matches)
    # 대진마다 4판이 승점 4 를 나눈다.
    assert sum(summary["points"].values()) == 12
    assert summary["chosen"] in summary["points"]
    assert summary["openings"]["set"] == "practice"


def test_the_middle_league_plays_its_own_candidates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(compare_piece_values, "openings_for", few_openings)

    arguments = ["--game", "middle-gungi", "--depths", "1", "--openings", "1"]
    assert compare_piece_values.main([*arguments, "--candidates", "draft", "mobility"]) == 0

    [match, summary] = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert (match["player"], match["opponent"]) == ("draft", "mobility")
    assert summary["game"] == "middle-gungi"
    assert set(summary["points"]) == {"draft", "mobility"}
    candidates = GAME_PIECE_VALUE_CANDIDATES["middle-gungi"]
    assert next(iter(candidates)) == "draft"
    # 리그가 고른 값 (ADR-0013).
    assert candidates["big-sliders"] == GAME_PIECE_VALUES["middle-gungi"]


def test_a_candidate_of_another_game_is_refused() -> None:
    with pytest.raises(SystemExit):
        compare_piece_values.main(["--candidates", "1-3-5", "draft"])


def test_a_single_candidate_is_refused() -> None:
    with pytest.raises(SystemExit):
        compare_piece_values.main(["--candidates", "1-3-5"])


def test_two_tables_that_play_alike_split_the_points(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """같은 값의 두 후보는 같은 수를 둔다. 목록의 순서가 승점을 주면 안 된다."""
    same = PIECE_VALUE_CANDIDATES["1-3-5"]
    monkeypatch.setattr(compare_piece_values, "openings_for", few_openings)
    monkeypatch.setitem(PIECE_VALUE_CANDIDATES, "1-2-3", same)

    arguments = ["--depths", "1", "--openings", "10", "--candidates", "1-3-5", "1-2-3"]
    assert compare_piece_values.main(arguments) == 0

    [match, summary] = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    # 시작 판마다 같은 판을 자리만 바꿔 두므로 승과 패가 같다.
    assert match["wins"] == match["losses"]
    assert summary["points"]["1-3-5"] == summary["points"]["1-2-3"]
