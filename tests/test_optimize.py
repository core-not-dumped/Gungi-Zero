"""Optuna 튜닝의 합성 루트: 탐색 범위, 계산량 고정, 중간 중단, 함께 쓰는 저장소."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import optuna
import pytest

from scripts import optimize
from scripts.optimize import (
    FIRST_TRIALS,
    enqueue_first_trials,
    generations_for,
    open_storage,
    report_schedule,
    suggest,
)
from scripts.shared.setups import SETUPS

NANO = SETUPS["nano-gungi"]
CHOICES = {
    "buffer_generations": 40,
    "episodes_per_generation": 400,
    "simulations": 200,
    "steps_per_generation": 50,
    "learning_rate": 3e-4,
    "c_puct": 1.5,
    "exploration_moves": 6,
    "dirichlet_epsilon": 0.2,
    "dirichlet_alpha": 1.0,
    "network": "6x96",
}


def test_every_suggested_value_reaches_the_setup() -> None:
    overrides = suggest(optuna.trial.FixedTrial(CHOICES))
    setup = optimize.apply_overrides(NANO, overrides)

    assert (setup.network.blocks, setup.network.channels) == (6, 96)
    assert setup.training.buffer_generations == 40
    assert setup.training.episodes_per_generation == 400
    assert setup.training.steps_per_generation == 50
    assert setup.training.learning_rate == 3e-4
    play = setup.training.self_play
    assert (play.simulations, play.c_puct, play.exploration_moves) == (200, 1.5, 6)
    assert play.root_noise is not None
    assert (play.root_noise.epsilon, play.root_noise.alpha) == (0.2, 1.0)


def test_the_ranges_are_the_agreed_ones() -> None:
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen: dict[str, list] = {}
    for _ in range(300):
        trial = study.ask()
        suggest(trial)
        for name, value in trial.params.items():
            seen.setdefault(name, []).append(value)
        study.tell(trial, 0.0)

    bounds = {
        "buffer_generations": (20, 80),
        "episodes_per_generation": (200, 600),
        "simulations": (100, 300),
        "steps_per_generation": (25, 150),
        "learning_rate": (1e-4, 1e-3),
        "c_puct": (1.0, 3.0),
        "exploration_moves": (0, 10),
        "dirichlet_epsilon": (0.15, 0.35),
        "dirichlet_alpha": (0.5, 2.0),
    }
    for name, (low, high) in bounds.items():
        assert low <= min(seen[name]) <= max(seen[name]) <= high, name
    assert set(seen["network"]) == {"4x64", "6x64", "6x96"}
    assert all(value % 50 == 0 for value in seen["episodes_per_generation"])
    assert set(seen) == set(bounds) | {"network"}


@pytest.mark.parametrize(
    ("episodes", "simulations", "generations"),
    [(200, 100, 200), (400, 100, 100), (600, 300, 22)],
)
def test_the_budget_of_simulations_fixes_the_number_of_generations(
    episodes: int, simulations: int, generations: int
) -> None:
    assert generations_for(4_000_000, episodes, simulations) == generations


def test_a_tiny_budget_still_trains_some_generations() -> None:
    assert generations_for(10, 600, 300) == 4


@pytest.mark.parametrize("generations", [4, 22, 100, 200])
def test_reports_come_at_quarters_and_the_final_score_from_the_end(generations: int) -> None:
    every, reports, final = report_schedule(generations)

    assert [percent for percent, _ in reports] == [25, 50, 75]
    # 보고하는 세대와 채점하는 세대는 모두 저장하는 세대다.
    saved = {g for g in range(1, generations + 1) if g % every == 0 or g == generations}
    assert {g for _, g in reports} <= saved
    assert set(final) <= saved
    assert final == sorted(set(final))
    assert final[-1] == generations
    assert 1 <= len(final) <= 3
    for percent, generation in reports:
        assert abs(generation / generations - percent / 100) <= every / generations


def test_two_workers_share_one_study(tmp_path: Path) -> None:
    path = tmp_path / "study" / "journal.log"
    first = optuna.create_study(study_name="s", storage=open_storage(path), load_if_exists=True)
    second = optuna.create_study(study_name="s", storage=open_storage(path), load_if_exists=True)

    trial = first.ask()
    trial.suggest_int("x", 0, 9)
    first.tell(trial, 1.0)

    assert len(second.trials) == 1
    assert second.ask().number == 1


class FakeRun:
    def __init__(self) -> None:
        self.name = ""
        self.config: dict = {}
        self.logged: list = []
        self.summary: dict = {}
        self.finished = False

    def log(self, metrics: dict, step: int) -> None:
        self.logged.append((metrics, step))

    def finish(self) -> None:
        self.finished = True


def fake_world(monkeypatch: pytest.MonkeyPatch, score) -> dict:
    """풀이·학습·채점·wandb 를 가짜로 바꾼다. `score(trial 번호, 세대)` 가 통과 수다."""
    world: dict[str, Any] = {"runs": [], "setups": [], "graded": [], "seeds": []}

    def fake_train(setup: Any, *, logger, generations, checkpoint_dir, **options: Any) -> None:
        world["setups"].append((setup, generations))
        checkpoint_dir.mkdir(parents=True)
        world["seeds"].append(options["seed"])
        (checkpoint_dir / "resume.pt").touch()
        every = setup.training.checkpoint_every
        for generation in range(1, generations + 1):
            if generation % every == 0 or generation == generations:
                (checkpoint_dir / f"generation-{generation:04d}.pt").touch()
            logger.log({"loss/total": 1.0}, step=generation)

    def fake_grade_trials(setup: Any, *args: Any, **kwargs: Any):
        def grade(file: Path) -> dict:
            number = len(world["setups"]) - 1
            generation = int(file.stem.split("-")[1])
            world["graded"].append((number, generation))
            return {"trials": {"passed": score(number, generation), "total": 200}}

        return grade

    def fake_wandb(*args: Any, **kwargs: Any) -> FakeRun:
        run = FakeRun()
        world["runs"].append(run)
        return run

    monkeypatch.setattr(optimize, "train_run", fake_train)
    monkeypatch.setattr(optimize, "grade_trials", fake_grade_trials)
    monkeypatch.setattr(optimize, "start_wandb", fake_wandb)
    monkeypatch.setattr(optimize, "load_solution_of", lambda setup, path: "solution")
    monkeypatch.setattr(optimize, "cached_dev_trials", lambda *args: ("dev",))
    return world


def arguments(tmp_path: Path, *more: str) -> list[str]:
    return [
        "--journal",
        str(tmp_path / "journal.log"),
        "--checkpoint-root",
        str(tmp_path / "checkpoints"),
        "--budget",
        "400000",
        "--device",
        "cpu",
        *more,
    ]


def test_trials_are_scored_by_the_last_checkpoints_and_keep_only_the_final_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 100 + generation)

    assert optimize.main(arguments(tmp_path, "--trials", "2")) == 0

    study = optuna.load_study(
        study_name="nano-optuna", storage=open_storage(tmp_path / "journal.log")
    )
    assert [t.state.name for t in study.trials] == ["COMPLETE", "COMPLETE"]
    for trial, (setup, generations), run in zip(
        study.trials, world["setups"], world["runs"], strict=True
    ):
        episodes = setup.training.episodes_per_generation
        simulations = setup.training.self_play.simulations
        assert generations == generations_for(400_000, episodes, simulations)
        _, _, final = report_schedule(generations)
        assert trial.value == pytest.approx(100 + sum(final) / len(final))
        assert trial.user_attrs["generations"] == generations
        assert run.finished
        assert run.name.startswith(f"t{trial.number:03d}")
        assert run.summary["dev/passed"] == trial.value
        [kept] = Path(trial.user_attrs["checkpoint_dir"]).glob("*.pt")
        assert kept.stem.endswith(f"{generations:04d}")
    # 처음 두 시도는 미리 넣어 둔 설정이다.
    assert study.trials[0].params["buffer_generations"] == 50
    assert study.trials[1].params["buffer_generations"] == 20


def test_a_second_worker_adds_trials_up_to_the_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 150)
    optimize.main(arguments(tmp_path, "--trials", "2"))

    optimize.main(arguments(tmp_path, "--trials", "3"))

    study = optuna.load_study(
        study_name="nano-optuna", storage=open_storage(tmp_path / "journal.log")
    )
    assert len(study.trials) == 3


def test_a_trial_far_behind_the_others_is_pruned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 여덟 번의 준비 뒤의 시도만 아주 낮다.
    world = fake_world(monkeypatch, lambda number, generation: 170 if number < 8 else 10)

    optimize.main(arguments(tmp_path, "--trials", "9"))

    study = optuna.load_study(
        study_name="nano-optuna", storage=open_storage(tmp_path / "journal.log")
    )
    pruned = study.trials[8]
    assert pruned.state.name == "PRUNED"
    # 첫 보고에서 끊어 끝까지 학습하지 않는다.
    assert [g for number, g in world["graded"] if number == 8] == [
        report_schedule(world["setups"][8][1])[1][0][1]
    ]
    assert world["runs"][8].finished


def test_a_worker_whose_trials_keep_failing_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(number: int, generation: int) -> int:
        raise RuntimeError("GPU 가 없다")

    fake_world(monkeypatch, broken)

    optimize.main(arguments(tmp_path, "--trials", "20"))

    study = optuna.load_study(
        study_name="nano-optuna", storage=open_storage(tmp_path / "journal.log")
    )
    assert [t.state.name for t in study.trials if t.state.name != "WAITING"] == ["FAIL"] * 3


def test_workers_starting_together_queue_the_first_trials_once(tmp_path: Path) -> None:
    path = tmp_path / "journal.log"
    optuna.create_study(study_name="s", storage=open_storage(path))

    def worker(_: int) -> None:
        study = optuna.load_study(study_name="s", storage=open_storage(path))
        enqueue_first_trials(study, path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(worker, range(6)))

    study = optuna.load_study(study_name="s", storage=open_storage(path))
    assert len(study.trials) == len(FIRST_TRIALS)


def test_the_mini_ranges_and_the_method_values() -> None:
    from scripts.optimize import suggest_mini

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen: dict[str, list] = {}
    for _ in range(600):
        trial = study.ask()
        suggest_mini(trial, "gumbel")
        for name, value in trial.params.items():
            seen.setdefault(name, []).append(value)
        study.tell(trial, 0.0)

    bounds = {
        "learning_rate": (1e-4, 3e-3),
        "steps_per_generation": (50, 400),
        "simulations": (32, 200),
        "episodes_per_generation": (50, 300),
        "buffer_generations": (5, 40),
        "initial_start_fraction": (0.1, 0.9),
        "c_scale": (0.03, 1.0),
    }
    for name, (low, high) in bounds.items():
        assert low <= min(seen[name]) <= max(seen[name]) <= high, name
    assert set(seen) == set(bounds) | {"network"}
    assert all(value % 4 == 0 for value in seen["simulations"])
    assert all(value % 50 == 0 for value in seen["episodes_per_generation"])
    # PUCT 에는 Gumbel 의 값(c_scale)과 시작 판 섞기가 없다 (ADR-0010).
    puct = suggest_mini(
        optuna.trial.FixedTrial(
            {
                "learning_rate": 1e-3,
                "steps_per_generation": 200,
                "simulations": 100,
                "episodes_per_generation": 150,
                "buffer_generations": 20,
                "c_puct": 1.5,
                "dirichlet_epsilon": 0.2,
                "network": "6x64",
            }
        ),
        "puct",
    )
    setup = optimize.apply_overrides(SETUPS["mini-gungi"], puct)
    assert setup.training.self_play.c_puct == 1.5
    assert setup.initial_start_fraction == 1
    assert setup.training.episodes_per_generation == 150


def test_every_gumbel_mini_value_reaches_the_self_play_setup() -> None:
    from scripts.optimize import suggest_mini
    from scripts.shared.hyperparameters import EVALUATION_GUMBEL

    chosen = {
        "learning_rate": 5e-4,
        "steps_per_generation": 120,
        "simulations": 64,
        "episodes_per_generation": 250,
        "buffer_generations": 32,
        "initial_start_fraction": 0.6,
        "c_scale": 0.5,
        "network": "6x96",
    }

    setup = optimize.apply_overrides(
        SETUPS["mini-gungi"], suggest_mini(optuna.trial.FixedTrial(chosen), "gumbel")
    )

    training = setup.training
    assert (training.learning_rate, training.steps_per_generation) == (5e-4, 120)
    assert (training.episodes_per_generation, training.buffer_generations) == (250, 32)
    assert training.self_play.simulations == 64
    assert training.self_play.gumbel is not None
    assert training.self_play.gumbel.c_scale == 0.5
    assert setup.initial_start_fraction == 0.6
    assert setup.start_walk_plies == (0, 8)
    assert (setup.network.blocks, setup.network.channels) == (6, 96)
    # 평가와 상대 패널의 값은 시도와 상관없다.
    assert EVALUATION_GUMBEL.c_scale == 0.1


def test_c_scale_is_refused_for_a_search_without_it() -> None:
    with pytest.raises(ValueError, match="c_scale"):
        optimize.apply_overrides(SETUPS["mini-gungi"], {"c_scale": 0.5})


def test_a_mini_trial_is_scored_by_the_panel_and_pruned_on_the_cheap_opponents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.shared.panel import CHEAP_OPPONENTS, PANEL_OPPONENTS

    world = fake_world(monkeypatch, lambda number, generation: 0)
    asked: list[tuple[int, tuple]] = []

    def fake_scorer(setup: Any, panel: Any, **options: Any):
        def score(path: Path, method: str, names: Any) -> dict:
            asked.append((int(path.stem.split("-")[1]), tuple(names)))
            assert method == "gumbel"
            return {**dict.fromkeys(names, 10.0), "total": 10.0 * len(names)}

        return "panel-fingerprint", score

    monkeypatch.setattr(optimize, "panel_scorer", fake_scorer)
    args = ["--game", "mini-gungi", "--trials", "1", *arguments(tmp_path)]

    assert optimize.main(args) == 0

    study = optuna.load_study(
        study_name="mini-optuna", storage=open_storage(tmp_path / "journal.log")
    )
    [trial] = study.trials
    assert study.user_attrs["panel"] == "panel-fingerprint"
    assert study.user_attrs["method"] == "gumbel"
    # 첫 시도는 옮겨 온 값이다.
    assert trial.params == {
        "learning_rate": 1e-3,
        "steps_per_generation": 200,
        "simulations": 100,
        "episodes_per_generation": 100,
        "buffer_generations": 10,
        "initial_start_fraction": 0.25,
        "c_scale": 0.1,
        "network": "4x64",
    }
    [(setup, generations)] = world["setups"]
    assert setup.training.self_play.gumbel is not None
    assert setup.start_walk_plies == (0, 8)
    assert generations == generations_for(400_000, 100, 100)
    _, reports, final = report_schedule(generations)
    assert [g for g, names in asked if names == CHEAP_OPPONENTS] == [g for _, g in reports]
    assert [g for g, names in asked if names == PANEL_OPPONENTS] == final
    assert trial.value == 50.0


def test_a_mini_study_refuses_another_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fingerprints = iter(["first", "second"])

    def fake_scorer(setup: Any, panel: Any, **options: Any):
        return next(fingerprints), lambda path, method, names: {"total": 0.0}

    monkeypatch.setattr(optimize, "panel_scorer", fake_scorer)
    args = ["--game", "mini-gungi", "--trials", "1", *arguments(tmp_path)]
    optimize.main(args)

    with pytest.raises(SystemExit):
        optimize.main(["--game", "mini-gungi", "--trials", "2", *arguments(tmp_path)])


def fake_panel(monkeypatch: pytest.MonkeyPatch, points) -> None:
    """상대 패널 채점을 가짜로 바꾼다. `points(체크포인트 폴더)` 가 승점의 합이다."""
    monkeypatch.setattr(
        optimize,
        "panel_scorer",
        lambda setup, panel, **options: (
            "panel-fingerprint",
            lambda path, method, names: {"total": points(path.parent)},
        ),
    )


def mini_arguments(tmp_path: Path, *more: str) -> list[str]:
    return ["--game", "mini-gungi", *arguments(tmp_path, *more)]


def load(tmp_path: Path, name: str) -> optuna.Study:
    return optuna.load_study(study_name=name, storage=open_storage(tmp_path / "journal.log"))


def test_a_mini_trial_leaves_only_the_final_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)

    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    [trial] = load(tmp_path, "mini-optuna").trials
    [kept] = Path(trial.user_attrs["checkpoint_dir"]).glob("*.pt")
    assert kept.name == f"generation-{trial.user_attrs['generations']:04d}.pt"


def test_confirming_reruns_the_chosen_trials_with_another_seed_without_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 0)
    scores = {"value": 300.0}
    fake_panel(monkeypatch, lambda directory: scores["value"])
    optimize.main(mini_arguments(tmp_path, "--trials", "2"))
    source = load(tmp_path, "mini-optuna")
    # 다른 시드의 점수가 낮아도 끝까지 돈다.
    scores["value"] = 100.0

    assert optimize.main(mini_arguments(tmp_path, "--confirm", "1", "0", "--seed", "1")) == 0

    confirmed = load(tmp_path, "mini-optuna-confirm").trials
    assert [t.state.name for t in confirmed] == ["COMPLETE", "COMPLETE"]
    assert [t.user_attrs["source"] for t in confirmed] == [1, 0]
    assert [t.params for t in confirmed] == [source.trials[1].params, source.trials[0].params]
    assert world["seeds"] == [0, 0, 1, 1]
    # 원래 study 는 그대로다.
    assert len(load(tmp_path, "mini-optuna").trials) == 2

    capsys.readouterr()
    optimize.main(mini_arguments(tmp_path, "--report"))

    output = capsys.readouterr().out
    assert "t001 평균 200.0 (시드 0: 300.0, 시드 1: 100.0)" in output


def test_the_confirmation_table_puts_the_highest_mean_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    scores = {"value": 0.0}
    fake_panel(monkeypatch, lambda directory: scores["value"])
    for total, value in ((1, 300.0), (2, 280.0)):
        scores["value"] = value
        optimize.main(mini_arguments(tmp_path, "--trials", str(total)))
    for number, value in (("0", 100.0), ("1", 260.0)):
        scores["value"] = value
        optimize.main(mini_arguments(tmp_path, "--confirm", number, "--seed", "1"))
    capsys.readouterr()

    optimize.main(mini_arguments(tmp_path, "--report"))

    table = capsys.readouterr().out.split("재확인")[1]
    assert table.index("t001 평균 270.0") < table.index("t000 평균 200.0")


@pytest.mark.parametrize(
    "more",
    [
        # 같은 시드는 확인이 아니다.
        ("--confirm", "0"),
        # 끝나지 않았거나 없는 시도.
        ("--confirm", "7", "--seed", "1"),
        # 계산량이 다르면 견줄 수 없다.
        ("--confirm", "0", "--seed", "1", "--budget", "800000"),
        ("--confirm", "0", "--seed", "1", "--method", "puct"),
    ],
)
def test_a_confirmation_that_cannot_be_compared_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more: tuple[str, ...]
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    with pytest.raises(SystemExit):
        optimize.main(mini_arguments(tmp_path, *more))

    with pytest.raises(KeyError):
        load(tmp_path, "mini-optuna-confirm")


def test_a_mini_study_refuses_another_training_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    with pytest.raises(SystemExit):
        optimize.main(mini_arguments(tmp_path, "--trials", "2", "--seed", "1"))


@pytest.mark.parametrize(
    "more",
    [
        # 같은 설정을 두 번 평균에 넣지 않는다.
        ("--confirm", "0", "--seed", "1"),
        ("--confirm", "1", "1", "--seed", "1"),
        # 재확인은 시드 하나로 한다. 시도마다 표본이 달라지면 평균을 견줄 수 없다.
        ("--confirm", "1", "--seed", "2"),
    ],
)
def test_every_trial_is_confirmed_once_with_one_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more: tuple[str, ...]
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    optimize.main(mini_arguments(tmp_path, "--trials", "2"))
    optimize.main(mini_arguments(tmp_path, "--confirm", "0", "--seed", "1"))

    with pytest.raises(SystemExit):
        optimize.main(mini_arguments(tmp_path, *more))

    assert len(load(tmp_path, "mini-optuna-confirm").trials) == 1


def test_a_study_without_a_recorded_seed_is_not_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    study = optuna.create_study(
        study_name="mini-optuna",
        storage=open_storage(tmp_path / "journal.log"),
        direction="maximize",
    )
    trial = study.ask()
    study.tell(trial, 1.0)

    with pytest.raises(SystemExit):
        optimize.main(mini_arguments(tmp_path, "--confirm", "0", "--seed", "1"))


def test_a_confirmation_left_waiting_by_a_stopped_worker_is_not_queued_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    optimize.main(mini_arguments(tmp_path, "--trials", "1"))
    params = load(tmp_path, "mini-optuna").trials[0].params
    optuna.create_study(
        study_name="mini-optuna-confirm",
        storage=open_storage(tmp_path / "journal.log"),
        direction="maximize",
    ).enqueue_trial(params, user_attrs={"source": 0, "seed": 1})

    optimize.main(mini_arguments(tmp_path, "--confirm", "0", "--seed", "1"))

    [trial] = load(tmp_path, "mini-optuna-confirm").trials
    assert trial.state.name == "COMPLETE"


def test_the_confirmation_report_names_the_top_trials_still_unconfirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    scores = {"value": 0.0}
    fake_panel(monkeypatch, lambda directory: scores["value"])
    for total, value in enumerate((100.0, 400.0, 300.0, 200.0), start=1):
        scores["value"] = value
        optimize.main(mini_arguments(tmp_path, "--trials", str(total)))
    capsys.readouterr()

    optimize.main(mini_arguments(tmp_path, "--confirm", "2", "--seed", "1"))

    assert "상위 3개 중 재확인이 끝나지 않은 시도: t001, t003" in capsys.readouterr().out


def test_a_failed_mini_trial_does_not_keep_the_resume_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)

    def broken(directory: Path) -> float:
        raise RuntimeError("GPU 가 없다")

    fake_panel(monkeypatch, broken)

    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    assert not list((tmp_path / "checkpoints").rglob("resume.pt"))


def test_the_budget_counts_the_games_of_each_mini_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)

    optimize.main(mini_arguments(tmp_path, "--trials", "4"))

    sizes = set()
    for setup, generations in world["setups"]:
        episodes = setup.training.episodes_per_generation
        sizes.add(episodes)
        assert generations == generations_for(
            400_000, episodes, setup.training.self_play.simulations
        )
    assert len(sizes) > 1


def test_a_mini_trial_out_of_memory_fails_and_the_worker_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_world(monkeypatch, lambda number, generation: 0)
    calls: list[int] = []

    def points(directory: Path) -> float:
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError("버퍼가 크다")
        return 1.0

    fake_panel(monkeypatch, points)

    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    states = [t.state.name for t in load(tmp_path, "mini-optuna").trials]
    assert states == ["FAIL", "COMPLETE"]


@pytest.mark.parametrize("error", [OSError("페이징 파일이 작다"), ConnectionError("wandb")])
def test_a_mini_trial_that_cannot_start_fails_and_the_worker_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> FakeRun:
        calls.append(1)
        if len(calls) == 1:
            raise error
        run = FakeRun()
        world["runs"].append(run)
        return run

    monkeypatch.setattr(optimize, "start_wandb", flaky)

    optimize.main(mini_arguments(tmp_path, "--trials", "1"))

    states = [t.state.name for t in load(tmp_path, "mini-optuna").trials]
    assert states == ["FAIL", "COMPLETE"]


@pytest.mark.parametrize(("more", "workers"), [((), 2), (("--self-play-workers", "4"), 4)])
def test_a_mini_trial_uses_few_self_play_workers_to_spare_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, more: tuple[str, ...], workers: int
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 0)
    fake_panel(monkeypatch, lambda directory: 1.0)

    optimize.main(mini_arguments(tmp_path, "--trials", "1", *more))

    [(setup, _)] = world["setups"]
    assert setup.training.self_play_workers == workers


def middle_arguments(tmp_path: Path, *more: str) -> list[str]:
    return ["--game", "middle-gungi", *arguments(tmp_path, *more)]


def test_the_middle_values_keep_the_network_and_add_the_gumbel_candidates() -> None:
    from scripts.optimize import suggest_mini

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen: dict[str, list] = {}
    for _ in range(200):
        trial = study.ask()
        suggest_mini(trial, "gumbel", "middle-gungi")
        for name, value in trial.params.items():
            seen.setdefault(name, []).append(value)
        study.tell(trial, 0.0)

    # 신경망 크기는 고르지 않고, 후보 수가 8·16·32 에서 고른 값이다 (스펙).
    assert "network" not in seen
    assert set(seen["considered"]) == {8, 16, 32}
    assert min(seen["learning_rate"]) >= 1e-4 and max(seen["learning_rate"]) <= 1e-3
    assert min(seen["simulations"]) >= 64 and max(seen["simulations"]) <= 300
    assert min(seen["weight_decay"]) >= 1e-5 and max(seen["weight_decay"]) <= 1e-3
    # 학습 방법 M1~M7 은 시도가 고르지 않고 항상 켠다.
    assert "weight_average_decay" not in seen
    assert 10 <= min(seen["buffer_generations"]) < 20
    assert 80 < max(seen["buffer_generations"]) <= 100

    setup = optimize.apply_overrides(
        SETUPS["middle-gungi"],
        suggest_mini(
            optuna.trial.FixedTrial(
                {
                    "learning_rate": 5e-4,
                    "steps_per_generation": 120,
                    "simulations": 64,
                    "episodes_per_generation": 250,
                    "buffer_generations": 12,
                    "initial_start_fraction": 0.6,
                    "c_scale": 0.5,
                    "considered": 32,
                    "weight_decay": 3e-4,
                }
            ),
            "gumbel",
            "middle-gungi",
        ),
    )
    assert setup.training.self_play.gumbel is not None
    assert setup.training.self_play.gumbel.considered == 32
    assert setup.training.weight_decay == 3e-4
    assert (setup.network.blocks, setup.network.channels) == (10, 128)


@pytest.mark.parametrize("game", ["mini-gungi", "middle-gungi"])
def test_the_training_methods_are_always_on_for_gumbel_gungi(game: str) -> None:
    """M1~M7 은 군의 학습에서 항상 켠다(소유자 결정). M5 는 Gumbel 에서만 켤 수 있다."""
    training = optimize.apply_overrides(SETUPS[game], {"method": "gumbel"}).training

    assert training.soft_policy_weight > 0  # M1
    assert training.opponent_policy_weight > 0  # M2
    assert training.short_value_weight > 0  # M3
    assert training.value_mix > 0  # M4
    assert training.surprise_fraction > 0  # M5
    assert training.learning_rate_decay_generations > 0  # M6
    assert training.weight_average_decay > 0  # M7
    # 틱택토·나노는 검증을 마친 설정이라 그대로다.
    assert SETUPS["nano-gungi"].training.soft_policy_weight == 0
    assert optimize.training_methods(game, "gumbel").startswith("soft_policy_weight=8.0")


def test_a_middle_trial_plays_in_rust_and_needs_a_panel_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = fake_world(monkeypatch, lambda number, generation: 0)
    seen: list[Any] = []

    def fake_scorer(setup: Any, panel: Any, **options: Any):
        seen.append((setup.name, panel))
        return "panel-fingerprint", lambda path, method, names: {"total": 1.0}

    monkeypatch.setattr(optimize, "panel_scorer", fake_scorer)
    checkpoint = tmp_path / "short.pt"
    checkpoint.write_bytes(b"x")

    # 짧게 학습한 세대가 아직 없으면 시작하지 않는다.
    with pytest.raises(SystemExit):
        optimize.main(middle_arguments(tmp_path, "--trials", "1"))

    optimize.main(
        middle_arguments(
            tmp_path,
            "--trials",
            "1",
            "--panel-checkpoint",
            str(checkpoint),
            "--policy-head",
            "products",
        )
    )

    study = load(tmp_path, "middle-optuna")
    assert study.user_attrs["policy_head"] == "products"
    assert seen[0][0] == "middle-gungi"
    [(setup, _)] = world["setups"]
    assert setup.training.self_play_engine == "rust"
    assert setup.network.policy_head == "products"
    assert "network" not in study.trials[0].params
    assert study.trials[0].params["considered"] == 16
    assert "middle" in world["runs"][0].name


def test_a_middle_trial_is_pruned_on_the_cheap_opponents_and_scored_once_at_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """미들도 미니처럼 25·50·75% 에서 값싼 상대(랜덤 AI·탐색 AI)로 채점해 뒤처지면 끊는다. 마지막
    점수는 전체 패널로 마지막 세대 하나만 채점하고(미니는 마지막 세 세대), 시작 판은 30개다.
    중간 채점을 뺐다가 다시 넣었다 (ADR-0013 §10)."""
    from scripts.shared.panel import CHEAP_OPPONENTS, PANEL_OPPONENTS

    fake_world(monkeypatch, lambda number, generation: 0)
    asked: list[tuple[int, tuple]] = []
    options_seen: list[dict] = []

    def fake_scorer(setup: Any, panel: Any, **options: Any):
        options_seen.append(options)

        def score(path: Path, method: str, names: Any) -> dict:
            asked.append((int(path.stem.split("-")[1]), tuple(names)))
            return {"total": 7.0}

        return "panel-fingerprint", score

    monkeypatch.setattr(optimize, "panel_scorer", fake_scorer)
    checkpoint = tmp_path / "short.pt"
    checkpoint.write_bytes(b"x")

    optimize.main(
        middle_arguments(tmp_path, "--trials", "1", "--panel-checkpoint", str(checkpoint))
    )

    [trial] = load(tmp_path, "middle-optuna").trials
    generations = trial.user_attrs["generations"]
    _, reports, _ = report_schedule(generations)
    assert [g for g, names in asked if names == CHEAP_OPPONENTS] == [g for _, g in reports]
    assert [(g, names) for g, names in asked if names == PANEL_OPPONENTS] == [
        (generations, PANEL_OPPONENTS)
    ]
    assert options_seen[0]["openings"] == optimize.MIDDLE_PANEL_OPENINGS == 30
    assert trial.value == 7.0


def test_a_middle_trial_trains_with_all_the_methods_and_lowers_the_rate_over_its_generations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """시도는 M1~M7 을 켜고 학습한다. 학습률은 시도의 세대 수에 걸쳐 내린다 (M6). study 에 방법의
    값이 남아, 방법이 다른 시도를 같은 study 에서 돌릴 수 없다."""
    world = fake_world(monkeypatch, lambda number, generation: 0)
    monkeypatch.setattr(
        optimize, "panel_scorer", lambda *a, **k: ("fingerprint", lambda *args: {"total": 1.0})
    )
    checkpoint = tmp_path / "short.pt"
    checkpoint.write_bytes(b"x")
    run = middle_arguments(tmp_path, "--trials", "1", "--panel-checkpoint", str(checkpoint))

    optimize.main(run)

    [(setup, generations)] = world["setups"]
    training = setup.training
    assert training.soft_policy_weight > 0 and training.opponent_policy_weight > 0
    assert training.short_value_weight > 0 and training.value_mix > 0
    assert training.surprise_fraction > 0 and training.weight_average_decay > 0
    assert training.learning_rate_decay_generations == generations
    study = load(tmp_path, "middle-optuna")
    assert study.user_attrs["training_methods"] == optimize.training_methods(
        "middle-gungi", "gumbel"
    )


def test_the_panel_is_scored_in_several_processes_for_the_middle_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """채점 프로세스 수는 미들에서 2 가 기본이고 `--score-workers` 로 바꾼다. 미니는 하나다. 탐색
    AI 의 엔진은 미들에서 Rust 가 기본이고 `--search-engine` 으로 바꾼다."""
    fake_world(monkeypatch, lambda number, generation: 0)
    options_seen: list[dict] = []

    def fake_scorer(setup: Any, panel: Any, **options: Any):
        options_seen.append(options)
        return "panel-fingerprint", lambda path, method, names: {"total": 1.0}

    monkeypatch.setattr(optimize, "panel_scorer", fake_scorer)
    checkpoint = tmp_path / "short.pt"
    checkpoint.write_bytes(b"x")
    panel = ["--panel-checkpoint", str(checkpoint)]

    optimize.main(middle_arguments(tmp_path, "--trials", "1", *panel))
    optimize.main(
        middle_arguments(
            tmp_path / "two",
            "--trials",
            "1",
            "--score-workers",
            "3",
            "--search-engine",
            "python",
            *panel,
        )
    )
    optimize.main(["--game", "mini-gungi", "--trials", "1", *arguments(tmp_path / "mini")])

    assert [options["workers"] for options in options_seen] == [2, 3, 1]
    # 탐색 AI 는 미들에서 Rust 가 기본이다 (같은 수, 훨씬 빠르다). 미니는 Python 이다.
    assert [options["search_engine"] for options in options_seen] == ["rust", "python", "python"]


def test_the_middle_batch_size_is_fixed_at_256_and_not_tuned() -> None:
    from scripts.optimize import suggest_mini

    assert SETUPS["middle-gungi"].training.batch_size == 256
    assert SETUPS["mini-gungi"].training.batch_size == 128
    trial = optuna.trial.FixedTrial(
        {
            "learning_rate": 5e-4,
            "steps_per_generation": 120,
            "simulations": 64,
            "episodes_per_generation": 250,
            "buffer_generations": 12,
            "initial_start_fraction": 0.6,
            "c_scale": 0.5,
            "considered": 16,
            "weight_decay": 1e-4,
            "weight_average_decay": 0.0,
        }
    )
    assert "batch_size" not in suggest_mini(trial, "gumbel", "middle-gungi")
