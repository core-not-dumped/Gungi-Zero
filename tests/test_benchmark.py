"""측정 명령의 스모크 테스트. 작은 설정으로 끝까지 돌아 필요한 값을 다 찍는지만 본다."""

import json

import pytest

from scripts.benchmark import PART_NAMES, main

SMALL = ["--game", "mini-gungi", "--device", "cpu", "--episodes", "2", "--parallel", "2"]
SMALL += ["--simulations", "4", "--steps", "2", "--no-cuda-graph"]


def printed_rows(capsys: pytest.CaptureFixture[str]) -> tuple[list[dict], str]:
    out = capsys.readouterr().out
    rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    return rows, out


def test_the_speed_is_reported_as_a_json_line_and_a_table(capsys) -> None:
    assert main([*SMALL, "--repeats", "2", "--workers", "1"]) == 0

    [row], out = printed_rows(capsys)
    for key in (
        "self_play_seconds",
        "training_seconds",
        "ms_per_move",
        "mean_batch",
        "remembered_fraction",
        "worker_startup_seconds",
    ):
        assert row[key] >= 0, key
    assert len(row["self_play_runs"]) == len(row["training_runs"]) == 2
    assert row["self_play_seconds"] == min(row["self_play_runs"])
    assert (row["workers"], row["parallel"], row["episodes"]) == (1, 2, 2)
    assert 1 <= row["mean_batch"] <= 2
    assert "| mini-gungi | puct | python | fp32 | 1 | 2 | cpu |" in out


def test_the_profile_splits_the_time_into_parts(capsys) -> None:
    assert main([*SMALL, "--profile"]) == 0

    [row], out = printed_rows(capsys)
    assert row["shares"].keys() == PART_NAMES.keys()
    assert sum(row["shares"].values()) == pytest.approx(1)
    assert row["shares"]["rules"] > 0
    assert row["shares"]["training"] > 0
    assert "| 룰 엔진 |" in out


def test_the_profile_refuses_worker_processes(capsys) -> None:
    with pytest.raises(ValueError):
        main([*SMALL, "--profile", "--workers", "2"])


def test_several_worker_counts_are_measured_in_turn(capsys) -> None:
    assert main([*SMALL, "--repeats", "1", "--workers", "1", "2"]) == 0

    rows, _ = printed_rows(capsys)
    assert [row["workers"] for row in rows] == [1, 2]
    assert rows[0]["moves"] == rows[1]["moves"]


def test_both_search_methods_are_measured_at_the_same_simulations(capsys) -> None:
    assert main([*SMALL, "--repeats", "1", "--workers", "1", "--method", "puct", "gumbel"]) == 0

    rows, out = printed_rows(capsys)
    assert [row["method"] for row in rows] == ["puct", "gumbel"]
    assert [row["simulations"] for row in rows] == [4, 4]
    assert "| mini-gungi | gumbel | python |" in out
