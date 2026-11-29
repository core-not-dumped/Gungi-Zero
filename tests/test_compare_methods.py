"""탐색 방식 비교 명령: 학습 → 채점 → 기록 → 이어 가기, 그리고 ADR-0009 의 선택 규칙."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ai.mcts import RootNoise
from ai.resnet import ResNetConfig
from ai.self_play import SelfPlayConfig
from ai.training import TrainingConfig
from eval.solver import Solution, Verdict, solve
from eval.trial_positions import Stratum, select_trials
from games.mini_gungi import Gungi
from scripts import compare_methods
from scripts.compare_methods import MissingRecords, decide
from scripts.shared.dev_trials import DEV_TRIAL_FINGERPRINT
from scripts.shared.overrides import apply_overrides
from scripts.shared.setups import SETUPS, gungi_variant
from scripts.shared.trials import fingerprint
from tests.solver_helpers import SMALL_NANO

NANO = SETUPS["nano-gungi"]


# --- 덮어쓰기 ---------------------------------------------------------------


def test_the_method_can_be_overridden_with_the_simulations() -> None:
    changed = apply_overrides(NANO, {"method": "gumbel", "simulations": 16})

    self_play = changed.training.self_play
    assert (self_play.method, self_play.simulations) == ("gumbel", 16)
    assert changed.training.episodes_per_generation == NANO.training.episodes_per_generation


def test_an_unknown_method_is_refused() -> None:
    with pytest.raises(ValueError, match="alphabeta"):
        apply_overrides(NANO, {"method": "alphabeta"})


def test_a_run_changes_only_the_method_the_simulations_and_the_checkpoints() -> None:
    setup = compare_methods.run_setup(NANO, "gumbel", 8, generations=100)

    assert setup.training.self_play.method == "gumbel"
    assert setup.training.self_play.simulations == 8
    assert setup.training.checkpoint_every == 20
    assert replace(setup.training, self_play=NANO.training.self_play, checkpoint_every=5) == (
        NANO.training
    )
    assert setup.network == NANO.network
    assert setup.initial_start_fraction == NANO.initial_start_fraction


# --- 규칙 -------------------------------------------------------------------


def record(
    method: str, simulations: int, seed: int, primary: int, secondary: int
) -> dict[str, Any]:
    """규칙이 읽는 만큼만 채운 기록 한 줄."""

    def graded(generation: int, passed: int) -> dict[str, Any]:
        return {
            "generation": generation,
            "passed": passed,
            "total": 200,
            "fingerprint": DEV_TRIAL_FINGERPRINT,
        }

    return {
        "method": method,
        "simulations": simulations,
        "seed": seed,
        "generations": 100,
        "primary": graded(100, primary),
        "secondary": [graded(generation, secondary) for generation in (20, 40, 60, 80, 100)],
    }


def records(
    scores: dict[tuple[str, int], tuple[list[int], list[int]]] | None = None,
) -> list[dict[str, Any]]:
    """30개 실행. 기본 점수는 모두 180 이고, `scores` 가 (방식, 탐색 횟수)의 시드별
    (주 점수, 보조 점수)를 바꾼다."""
    scores = scores or {}
    rows = []
    for method in ("puct", "gumbel"):
        for simulations in (4, 8, 16, 32, 100):
            primary, secondary = scores.get((method, simulations), ([180] * 3, [180] * 3))
            for seed in (0, 1, 2):
                rows.append(record(method, simulations, seed, primary[seed], secondary[seed]))
    return rows


def test_clause_1_picks_the_higher_primary_score_at_16_from_three_trials_of_mean() -> None:
    # 평균 차이가 꼭 3판이다.
    decision = decide(records({("gumbel", 16): ([181, 183, 185], [170] * 3)}))

    assert (decision.method, decision.clause) == ("gumbel", 1)
    assert decision.scores["primary@16"] == {"puct": 180, "gumbel": 183}


def test_clause_2_compares_the_last_secondary_score_when_the_primary_is_close() -> None:
    # 주 점수의 평균 차이는 8/3 판이라 3판보다 작다.
    decision = decide(
        records(
            {
                ("puct", 16): ([180, 180, 180], [150, 150, 150]),
                ("gumbel", 16): ([182, 183, 183], [150, 140, 151]),
            }
        )
    )

    assert (decision.method, decision.clause) == ("puct", 2)


def test_clause_3_keeps_puct_when_neither_score_separates_them() -> None:
    decision = decide(records({("gumbel", 16): ([182, 182, 182], [182, 182, 182])}))

    assert (decision.method, decision.clause) == ("puct", 3)


def test_clause_4_reports_instead_of_choosing_when_gumbel_falls_behind_at_100() -> None:
    # 1 이라면 Gumbel 을 골랐다.
    decision = decide(
        records(
            {
                ("gumbel", 16): ([190] * 3, [190] * 3),
                ("gumbel", 100): ([177, 177, 177], [180] * 3),
            }
        )
    )

    assert (decision.method, decision.clause) == (None, 4)


def test_clause_4_needs_three_trials_of_mean() -> None:
    decision = decide(
        records({("gumbel", 16): ([190] * 3, [190] * 3), ("gumbel", 100): ([178] * 3, [180] * 3)})
    )

    assert (decision.method, decision.clause) == ("gumbel", 1)


def test_the_rule_does_not_judge_with_a_run_missing() -> None:
    rows = [
        row
        for row in records()
        if (row["method"], row["simulations"], row["seed"]) != ("gumbel", 4, 2)
    ]

    with pytest.raises(MissingRecords, match=r"gumbel.*4.*2"):
        decide(rows)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda row: row.update(generations=50),
        lambda row: row["primary"].update(fingerprint="other"),
        lambda row: row["secondary"][-1].update(generation=80),
    ],
)
def test_the_rule_does_not_judge_with_a_record_of_another_experiment(spoil: Any) -> None:
    rows = records()
    spoil(rows[0])

    with pytest.raises(MissingRecords):
        decide(rows)


def test_the_rule_does_not_judge_with_a_run_recorded_twice() -> None:
    rows = records()

    with pytest.raises(MissingRecords, match="두 번"):
        decide([*rows, rows[0]])


def test_the_decide_mode_prints_the_method_and_the_clause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "records.jsonl"
    rows = records({("gumbel", 16): ([190] * 3, [180] * 3)})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert compare_methods.main(["--decide", "--records", str(path)]) == 0

    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert (printed["method"], printed["clause"]) == ("gumbel", 1)


# --- 학습 → 채점 → 기록 → 이어 가기 --------------------------------------------


class FakeRun:
    def __init__(self, name: str, group: str, config: dict[str, Any]) -> None:
        self.name, self.group, self.config = name, group, dict(config)
        self.logged: list[tuple[dict[str, Any], int]] = []
        self.finished = False

    def log(self, metrics: dict[str, Any], step: int) -> None:
        self.logged.append((dict(metrics), step))

    def finish(self) -> None:
        self.finished = True


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(Gungi(SMALL_NANO), move_limit=SMALL_NANO.move_limit)


def small_setup(game: Gungi) -> Any:
    def end_reason(position: Any) -> str:
        reason = game.end_reason(position)
        assert reason is not None
        return reason.name

    training = TrainingConfig(
        SelfPlayConfig(simulations=4, root_noise=RootNoise(1.0, 0.25), exploration_moves=2),
        episodes_per_generation=2,
        buffer_generations=2,
        steps_per_generation=1,
        batch_size=4,
    )
    return replace(
        NANO,
        name="small-nano",
        game=game,
        variant=gungi_variant(SMALL_NANO),
        end_reason=end_reason,
        network=ResNetConfig(1, 4),
        training=training,
        initial_start_fraction=1.0,
    )


@pytest.fixture
def small_command(small: Solution, monkeypatch: pytest.MonkeyPatch) -> list[FakeRun]:
    """명령을 작은 나노 변형과 연습용 판 몇 개로 돌린다. 학습과 채점은 진짜다."""
    game = small.game
    assert isinstance(game, Gungi)
    strata: tuple[Stratum[Any], ...] = (
        Stratum("draw", 2, lambda position, value: value.verdict is Verdict.DRAW),
        Stratum("win", 2, lambda position, value: value.verdict is Verdict.WIN),
    )
    trials = select_trials(small, strata, seed=0)
    runs: list[FakeRun] = []

    def start_wandb(mode: str, *, name: str, group: str, config: dict[str, Any]) -> FakeRun:
        runs.append(FakeRun(name, group, config))
        return runs[-1]

    monkeypatch.setattr(compare_methods, "base_setup", lambda: small_setup(game))
    monkeypatch.setattr(compare_methods, "load_solution_of", lambda setup, path: small)
    monkeypatch.setattr(compare_methods, "cached_dev_trials", lambda *args: trials)
    monkeypatch.setattr(compare_methods, "DEV_TRIAL_FINGERPRINT", fingerprint(game, trials))
    monkeypatch.setattr(compare_methods, "start_wandb", start_wandb)
    return runs


def read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_small_runs_train_grade_record_resume_and_leave_the_rule_waiting(
    small_command: list[FakeRun], tmp_path: Path
) -> None:
    path = tmp_path / "records.jsonl"
    arguments = [
        "--simulations=2",
        "--seeds=0",
        "--generations=1",
        "--device=cpu",
        "--wandb=disabled",
        f"--checkpoint-root={tmp_path / 'runs'}",
        f"--records={path}",
    ]

    assert compare_methods.main(arguments) == 0

    rows = read_records(path)
    assert [(row["method"], row["simulations"], row["seed"]) for row in rows] == [
        ("puct", 2, 0),
        ("gumbel", 2, 0),
    ]
    for row in rows:
        assert row["generations"] == 1
        assert row["primary"]["generation"] == 1
        assert row["primary"]["total"] == 4
        assert [stratum["name"] for stratum in row["primary"]["strata"]] == ["draw", "win"]
        assert len(row["primary"]["failed"]) == 4 - row["primary"]["passed"]
        assert [graded["generation"] for graded in row["secondary"]] == [1]
        assert row["fingerprint"] == row["primary"]["fingerprint"]
        assert len(row["generation_seconds"]) == 1
    # wandb 는 방식·탐색 횟수로 묶는다.
    assert [
        (run.group, run.config["method"], run.config["simulations"]) for run in small_command
    ] == [
        ("puct-sims2", "puct", 2),
        ("gumbel-sims2", "gumbel", 2),
    ]
    assert all(run.finished for run in small_command)
    steps = [step for _, step in small_command[1].logged]
    assert steps == sorted(steps)
    assert "dev/primary" in small_command[1].logged[-1][0]

    # 끝난 실행은 다시 돌리지 않는다.
    assert compare_methods.main(arguments) == 0
    assert len(read_records(path)) == 2
    assert len(small_command) == 2

    # 30개가 다 있지 않으면 규칙은 판단하지 않는다.
    assert compare_methods.main(["--decide", f"--records={path}"]) == 1


def test_a_stopped_run_is_set_aside_and_trained_again(
    small_command: list[FakeRun], tmp_path: Path
) -> None:
    root = tmp_path / "runs"
    stopped = root / "puct-sims2-seed0"
    stopped.mkdir(parents=True)
    (stopped / "generation-0001.pt").write_bytes(b"stopped")
    path = tmp_path / "records.jsonl"

    arguments = [
        "--methods=puct",
        "--simulations=2",
        "--seeds=0",
        "--generations=1",
        "--device=cpu",
        f"--checkpoint-root={root}",
        f"--records={path}",
    ]
    assert compare_methods.main(arguments) == 0

    assert len(read_records(path)) == 1
    aside = [folder for folder in root.iterdir() if folder.name.startswith("puct-sims2-seed0-")]
    assert len(aside) == 1
    assert (aside[0] / "generation-0001.pt").read_bytes() == b"stopped"


def test_the_command_stops_before_training_when_the_dev_trials_changed(
    small_command: list[FakeRun], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compare_methods, "DEV_TRIAL_FINGERPRINT", "0" * 64)

    with pytest.raises(SystemExit):
        compare_methods.main(
            ["--seeds=0", f"--checkpoint-root={tmp_path}", f"--records={tmp_path / 'r.jsonl'}"]
        )
    assert small_command == []
    assert not (tmp_path / "r.jsonl").exists()


def test_the_expected_dev_fingerprint_is_the_one_in_adr_0009_and_the_spec() -> None:
    adr = Path("docs/adr/0009-gumbel-beside-puct-with-a-preregistered-rule.md")
    short = f"{DEV_TRIAL_FINGERPRINT[:8]}…{DEV_TRIAL_FINGERPRINT[-6:]}"
    assert short in adr.read_text(encoding="utf-8")
    assert DEV_TRIAL_FINGERPRINT in Path(".scratch/gumbel/spec.md").read_text(encoding="utf-8")


def test_a_short_run_cannot_go_into_the_records_of_the_experiment(
    small_command: list[FakeRun],
) -> None:
    with pytest.raises(SystemExit):
        compare_methods.main(["--seeds=0", "--generations=1"])
    assert small_command == []
