"""Elo 를 잰 기록에서 난이도 단계를 만드는 합성 루트."""

import json
from pathlib import Path

import pytest
import torch

from ai.resnet import ResNet
from eval.solver import Value, Verdict
from scripts import make_levels, rate
from scripts.shared.levels import Level, load_levels
from scripts.shared.setups import SETUPS
from tests.test_rate import some_openings

SETUP = SETUPS["nano-gungi"]


class FakeRun:
    def __init__(self) -> None:
        self.config: dict = {}

    def log(self, metrics: dict, step: int) -> None:
        pass

    def finish(self) -> None:
        pass


class AllDraws:
    """모든 국면이 무승부인 풀이. 완벽한 상대가 아무 합법수나 둔다."""

    def __init__(self) -> None:
        self.game = SETUP.game

    def value(self, position: object) -> Value:
        return Value(Verdict.DRAW, None)


def rating_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Path:
    """세대 셋을 2번 탐색으로 잰 Elo 기록."""
    checkpoints = tmp_path / "run"
    checkpoints.mkdir()
    for number in (1, 2, 3):
        torch.manual_seed(number)
        network = ResNet(SETUP.game.tensor_shape, SETUP.game.action_space_size, SETUP.network)
        torch.save(network.state_dict(), checkpoints / f"generation-{number:04d}.pt")
    monkeypatch.setattr(rate, "start_wandb", lambda mode: FakeRun())
    monkeypatch.setattr(rate, "openings_for", some_openings)
    monkeypatch.setattr(make_levels, "openings_for", some_openings)
    rating = ["--checkpoint-dir", str(checkpoints), "--device", "cpu"]
    rate.main([*rating, "--openings", "2", "--simulations", "2"])
    log = tmp_path / "elo.log"
    # wandb 가 섞어 찍는 줄은 건너뛴다.
    log.write_text("wandb: 안내\n" + capsys.readouterr().out + "wandb: 끝\n", encoding="utf-8")
    return log


def build(log: Path, output: Path) -> Level:
    """단계를 만들고 맨 위 단계를 돌려준다. 단계 파일은 점수 순이다."""
    arguments = ["--elo-log", str(log), "--device", "cpu", "--output", str(output)]
    # 작은 대진의 점수는 거칠어 오차를 넓힌다.
    assert make_levels.main([*arguments, "--targets", "0", "--tolerance", "1000"]) == 0
    levels = load_levels(output)
    assert levels.game == "nano-gungi"
    ratings = [level.rating for level in levels.levels]
    assert ratings == sorted(ratings)
    below = [level for level in levels.levels if level.runner_ups]
    [top] = [level for level in levels.levels if not level.runner_ups]
    assert len(below) == 1
    for level in below:
        assert level.kind == "network"
        # 가중치는 단계 파일 옆에 복사해 둔다.
        assert Path(level.path).parent == output.with_suffix("")
        assert Path(level.path).is_file()
        # 기록의 탐색 횟수(2)가 기반 탐색 횟수보다 적다.
        assert level.simulations == 2
        assert 0 < level.runner_up_probability <= 1
    return top


def test_without_a_solution_the_strongest_generation_is_the_top_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = rating_log(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(make_levels, "solution_of", lambda setup, path: None)

    top = build(log, tmp_path / "levels.json")

    assert top.kind == "network"
    assert top.simulations == 2
    assert top.runner_up_probability == 0


def test_with_a_solution_the_perfect_opponent_is_the_top_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = rating_log(tmp_path, monkeypatch, capsys)
    solution = tmp_path / "solution.pickle"
    monkeypatch.setattr(make_levels, "solution_of", lambda setup, path: solution)
    monkeypatch.setattr(make_levels, "load_solution_of", lambda setup, path: AllDraws())

    top = build(log, tmp_path / "levels.json")

    assert top.kind == "perfect"
    assert top.path == str(solution)


def test_a_log_without_a_finished_rating_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "elo.log"
    log.write_text("대진 10/287\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        make_levels.main(["--elo-log", str(log)])


MINI = SETUPS["mini-gungi"]


def mini_rating_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Path:
    """미니 세대 둘 중 뒤의 것과 탐색 AI 깊이 1 을 Gumbel 2번 탐색으로 잰 Elo 기록."""
    checkpoints = tmp_path / "run"
    checkpoints.mkdir()
    for number in (1, 2):
        torch.manual_seed(number)
        network = ResNet(MINI.game.tensor_shape, MINI.game.action_space_size, MINI.network)
        torch.save(network.state_dict(), checkpoints / f"generation-{number:04d}.pt")
    monkeypatch.setattr(rate, "start_wandb", lambda mode: FakeRun())
    monkeypatch.setattr(rate, "openings_for", some_openings)
    monkeypatch.setattr(make_levels, "openings_for", some_openings)
    rating = ["--game", "mini-gungi", "--checkpoint-dir", str(checkpoints), "--device", "cpu"]
    options = ["--openings", "1", "--simulations", "2", "--search-depths", "1"]
    rate.main([*rating, *options, "--method", "gumbel", "--generations", "2"])
    log = tmp_path / "elo.log"
    log.write_text(capsys.readouterr().out, encoding="utf-8")
    return log


def test_the_mini_levels_keep_the_ratings_of_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = mini_rating_log(tmp_path, monkeypatch, capsys)
    output = tmp_path / "levels.json"
    arguments = ["--elo-log", str(log), "--device", "cpu", "--output", str(output)]

    assert make_levels.main([*arguments, "--tolerance", "1000"]) == 0

    _, summary = make_levels.read_rating_log(log)
    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    loaded = load_levels(output)
    assert loaded.game == "mini-gungi"
    levels = loaded.levels
    ratings = [level.rating for level in levels]
    assert ratings == sorted(ratings)
    # 탐색 AI 는 후보의 점수를 재는 상대일 뿐 단계가 아니다.
    assert all(level.kind == "network" for level in levels)
    # 후보는 탐색 AI 와 맨 위와 둔다(랜덤 AI 와는 두지 않는다).
    assert {pair["opponent"] for pair in report["pairs"]} == {-1, 2}
    # Elo 를 재지 않은 이른 세대(1)도 약한 기반이다.
    assert {Path(c["path"]).name for c in report["candidates"]} == {
        "generation-0001.pt",
        "generation-0002.pt",
    }
    # 맨 위(가장 강한 세대)는 Elo 를 잰 방식 그대로 둔다. 아래 단계는 PUCT 다.
    [top] = [level for level in levels if level.kind == "network" and not level.runner_ups]
    assert top.method == "gumbel"
    # 기록의 점수를 고정한다: 새 대진이 맨 위의 점수를 바꾸지 않는다.
    assert top.rating == round(dict(summary["ratings"])[2], 1)
    assert all(level.method == "puct" for level in levels if level.runner_up_probability > 0)


def test_several_targets_can_be_refined_in_the_same_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """한 바퀴에 둘 이상의 목표가 확률을 다시 잴 때, 아직 두지 않은 후보의 점수를 읽지 않는다."""
    log = rating_log(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(make_levels, "solution_of", lambda setup, path: None)
    monkeypatch.setattr(make_levels, "LEVEL_REFINE_ROUNDS", 1)
    output = tmp_path / "levels.json"
    arguments = ["--elo-log", str(log), "--device", "cpu", "--output", str(output)]

    # 오차가 아주 작아 두 목표 모두 다시 잰다.
    targets = ["--targets", "-400", "-300", "--tolerance", "0.001"]
    assert make_levels.main([*arguments, *targets]) == 0


def test_the_weak_bases_can_be_chosen_by_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = rating_log(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(make_levels, "solution_of", lambda setup, path: None)
    output = tmp_path / "levels.json"
    arguments = ["--elo-log", str(log), "--device", "cpu", "--output", str(output)]

    bases = ["--bases", "2", "3", "--targets", "0", "--tolerance", "1000"]
    assert make_levels.main([*arguments, *bases]) == 0

    report = json.loads(capsys.readouterr().out.splitlines()[-1])
    _, summary = make_levels.read_rating_log(log)
    ratings = dict(summary["ratings"])
    strongest = max(ratings, key=lambda generation: (ratings[generation], generation))
    # 가장 강한 세대는 늘 기반이다. 첫 저장 세대(기본 기반)는 고른 것이 아니면 빠진다.
    used = {Path(candidate["path"]).name for candidate in report["candidates"]}
    assert used == {f"generation-{number:04d}.pt" for number in (strongest, 2, 3)}


def test_a_base_without_a_checkpoint_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = rating_log(tmp_path, monkeypatch, capsys)

    with pytest.raises(SystemExit):
        make_levels.main(["--elo-log", str(log), "--bases", "7"])
