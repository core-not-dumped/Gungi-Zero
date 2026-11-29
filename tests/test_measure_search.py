"""탐색 AI 를 재는 명령. 시작 판은 초기 국면에서 한 수를 둔 판으로 바꾼다."""

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import measure_search
from scripts.shared.openings import Openings


def few_openings(setup: Any, count: int, solution: Path | None = None, **_: Any) -> Openings:
    game = setup.game
    start = game.initial_position()
    moves = game.legal_moves(start)[:count]
    return Openings([game.apply_move(start, move) for move in moves], "test_openings", "abc")


def test_each_depth_reports_its_time_and_a_record_for_each_seat(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(measure_search, "openings_for", few_openings)

    arguments = ["--depths", "1", "--openings", "2", "--timing-openings", "1"]
    assert measure_search.main(arguments) == 0

    [record] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert record["depth"] == 1
    assert record["openings"] == {"set": "test", "count": 2, "fingerprint": "abc"}
    assert record["seconds_per_move"]["initial"] > 0
    for seat in ("first", "second"):
        assert sum(record["against_random"][seat].values()) == 2


def test_the_search_ai_sits_on_the_named_seat() -> None:
    game = measure_search.SETUPS["tictactoe"].game
    start = game.initial_position()
    opening = game.apply_move(start, game.legal_moves(start)[0])

    results = measure_search.play_opening("tictactoe", 1, 0, opening)

    assert set(results) == {"first", "second"}
    # 한 수 앞을 보는 쪽은 랜덤 AI 에게 진 판이 있어도 결과는 셋 중 하나다.
    assert set(results.values()) <= {"win", "draw", "loss"}
