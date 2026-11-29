"""Elo 를 잰 기록에서 난이도 단계를 만드는 합성 루트."""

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


def build(log: Path, output: Path) -> list[Level]:
    arguments = ["--elo-log", str(log), "--device", "cpu", "--output", str(output)]
    # 작은 대진의 점수는 거칠어 오차를 넓힌다.
    assert make_levels.main([*arguments, "--targets", "0", "--tolerance", "1000"]) == 0
    levels = load_levels(output)
    assert levels.game == "nano-gungi"
    ratings = [level.rating for level in levels.levels]
    assert ratings[:-1] == sorted(ratings[:-1])
    below = levels.levels[:-1]
    assert len(below) == 1
    for level in below:
        assert level.kind == "network"
        # 가중치는 단계 파일 옆에 복사해 둔다.
        assert Path(level.path).parent == output.with_suffix("")
        assert Path(level.path).is_file()
        # 기록의 탐색 횟수(2)가 기반 탐색 횟수보다 적다.
        assert level.simulations == 2
        assert 0 < level.runner_up_probability <= 1
        assert level.runner_ups > 0
    return list(levels.levels)


def test_without_a_solution_the_strongest_generation_is_the_top_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    log = rating_log(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(make_levels, "solution_of", lambda setup, path: None)

    top = build(log, tmp_path / "levels.json")[-1]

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

    top = build(log, tmp_path / "levels.json")[-1]

    assert top.kind == "perfect"
    assert top.path == str(solution)


def test_a_log_without_a_finished_rating_is_refused(tmp_path: Path) -> None:
    log = tmp_path / "elo.log"
    log.write_text("대진 10/287\n", encoding="utf-8")

    with pytest.raises(SystemExit):
        make_levels.main(["--elo-log", str(log)])
