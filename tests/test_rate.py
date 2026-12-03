"""저장한 세대들의 Elo 를 매기는 합성 루트."""

import json
from pathlib import Path
from typing import Any

import pytest
import torch

from ai.resnet import ResNet, ResNetConfig
from scripts import rate
from scripts.shared.openings import Openings, spread
from scripts.shared.setups import SETUPS

SETUP = SETUPS["nano-gungi"]


def save_generations(directory: Path, numbers: tuple[int, ...]) -> None:
    for number in numbers:
        torch.manual_seed(number)
        network = ResNet(SETUP.game.tensor_shape, SETUP.game.action_space_size, SETUP.network)
        torch.save(network.state_dict(), directory / f"generation-{number:04d}.pt")


def some_openings(setup: Any, count: int, solution: Path | None = None, **_: Any) -> Openings:
    """풀이 대신 초기 국면에서 한 수를 둔 판들."""
    game = setup.game
    start = game.initial_position()
    moves = game.legal_moves(start)[:count]
    return Openings([game.apply_move(start, move) for move in moves], "trial_positions", "abc")


@pytest.fixture(autouse=True)
def without_a_solution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rate, "openings_for", some_openings)


def test_spread_takes_evenly_spaced_items() -> None:
    assert spread(range(200), 4) == [0, 50, 100, 150]
    assert spread("abcde", 5) == list("abcde")


@pytest.mark.parametrize("count", [0, 6])
def test_spread_refuses_a_count_it_cannot_take(count: int) -> None:
    with pytest.raises(ValueError):
        spread("abcde", count)


def test_another_game_is_rated_with_its_own_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mini = SETUPS["mini-gungi"]
    torch.manual_seed(0)
    network = ResNet(mini.game.tensor_shape, mini.game.action_space_size, mini.network)
    torch.save(network.state_dict(), tmp_path / "generation-0005.pt")
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--game", "mini-gungi", "--checkpoint-dir", str(tmp_path), "--device", "cpu"]
    assert rate.main([*arguments, "--openings", "1", "--simulations", "2"]) == 0

    assert run.config["game"] == "mini-gungi"
    assert run.config["variant"] == mini.variant
    assert [step for _, step in run.logged] == [5]


class FakeRun:
    def __init__(self) -> None:
        self.config: dict = {}
        self.logged: list = []
        self.finished = False

    def log(self, metrics: dict, step: int) -> None:
        self.logged.append((metrics, step))

    def finish(self) -> None:
        self.finished = True


def test_it_logs_one_rating_per_generation_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save_generations(tmp_path, (1, 2, 3))
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--checkpoint-dir", str(tmp_path), "--device", "cpu"]
    arguments += ["--openings", "2", "--simulations", "2"]
    assert rate.main(arguments) == 0

    assert [step for _, step in run.logged] == [1, 2, 3]
    assert all("elo/rating" in metrics for metrics, _ in run.logged)
    assert run.finished
    # 종료 규칙이 다른 학습의 Elo 와 섞이지 않게 남긴다 (ADR-0004).
    assert run.config["variant"] == SETUP.variant
    assert run.config["elo"]["anchor"] == "random"
    assert run.config["elo"]["openings"] == 2
    assert run.config["elo"]["openings_from"] == "trial_positions"
    assert run.config["elo"]["openings_fingerprint"] == "abc"
    assert run.config["elo"]["simulations"] == 2
    assert run.config["checkpoint_dir"] == str(tmp_path)
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert [generation for generation, _ in summary["ratings"]] == [1, 2, 3]
    assert [rating for _, rating in summary["ratings"]] == [
        metrics["elo/rating"] for metrics, _ in run.logged
    ]
    # 대진마다 시작 판의 두 배를 둔다.
    assert all(pair["wins"] + pair["draws"] + pair["losses"] == 4 for pair in summary["pairs"])


def test_checkpoints_kept_every_few_generations_are_rated_at_their_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    save_generations(tmp_path, (5, 10, 12))
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--checkpoint-dir", str(tmp_path), "--device", "cpu"]
    assert rate.main([*arguments, "--openings", "1", "--simulations", "2"]) == 0

    assert [step for _, step in run.logged] == [5, 10, 12]
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    played = {pair[side] for pair in summary["pairs"] for side in ("player", "opponent")}
    assert played == {0, 5, 10, 12}


def test_a_folder_without_checkpoints_is_refused_before_wandb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    def never(mode: Any) -> None:
        raise AssertionError("run 을 열지 않는다")

    monkeypatch.setattr(rate, "start_wandb", never)

    with pytest.raises(SystemExit):
        rate.main(["--checkpoint-dir", str(tmp_path), "--device", "cpu"])


@pytest.mark.parametrize("workers", [1, 2])
def test_only_the_chosen_generations_are_rated_by_any_number_of_workers(
    workers: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    save_generations(tmp_path, (5, 10, 15, 20))
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--checkpoint-dir", str(tmp_path), "--device", "cpu", "--openings", "1"]
    arguments += ["--simulations", "2", "--generations", "20", "5", "--workers", str(workers)]
    assert rate.main(arguments) == 0

    assert [step for _, step in run.logged] == [5, 20]
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    # 성적은 끝난 순서가 아니라 대진 순서다.
    assert [(p["player"], p["opponent"]) for p in summary["pairs"]] == [(5, 0), (20, 0), (20, 5)]


def test_a_generation_without_a_checkpoint_is_refused(tmp_path: Path) -> None:
    save_generations(tmp_path, (5,))

    with pytest.raises(SystemExit):
        rate.main(["--checkpoint-dir", str(tmp_path), "--generations", "6"])


def test_search_ais_join_the_ladder_and_get_their_own_ratings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mini = SETUPS["mini-gungi"]
    for number in (1, 2):
        torch.manual_seed(number)
        network = ResNet(mini.game.tensor_shape, mini.game.action_space_size, mini.network)
        torch.save(network.state_dict(), tmp_path / f"generation-{number:04d}.pt")
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--game", "mini-gungi", "--checkpoint-dir", str(tmp_path), "--device", "cpu"]
    arguments += ["--openings", "1"]
    assert rate.main([*arguments, "--simulations", "2", "--search-depths", "2", "1"]) == 0

    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert [depth for depth, _ in summary["search_ratings"]] == [1, 2]
    played = {(pair["player"], pair["opponent"]) for pair in summary["pairs"]}
    # 랜덤 AI, 한 단계 얕은 탐색 AI, 랜덤 AI 와 두는 세대들(1·2).
    assert {(-1, 0), (1, -1), (2, -1), (-2, 0), (-2, -1), (1, -2), (2, -2)} <= played
    assert run.config["elo"]["search_depths"] == [1, 2]
    metrics, step = run.logged[-1]
    assert step == 2
    assert set(metrics) == {"elo/search_1", "elo/search_2"}


def test_weak_search_ais_bridge_random_and_the_shallowest_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    game = SETUPS["middle-gungi"].game
    network = ResNet(
        game.tensor_shape, game.action_space_size, ResNetConfig(1, 4, policy_head="planes")
    )
    torch.save(network.state_dict(), tmp_path / "generation-0001.pt")
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)

    arguments = ["--game", "middle-gungi", "--checkpoint-dir", str(tmp_path), "--device", "cpu"]
    arguments += ["--openings", "2", "--simulations", "2", "--weak-search"]
    with pytest.raises(SystemExit):
        rate.main([*arguments, "--search-depths", "2"])
    with pytest.raises(SystemExit):
        rate.main([*arguments, "--search-depths", "1", "--game", "mini-gungi"])
    assert rate.main([*arguments, "--search-depths", "1"]) == 0

    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    played = {(pair["player"], pair["opponent"]) for pair in summary["pairs"]}
    # 랜덤 AI(0) → 90% → 50% → 깊이 1(-1). 이웃끼리만 둔다.
    assert {(-190, 0), (-150, -190), (-1, -150), (1, -1)} == played
    assert [rated[:2] for rated in summary["weak_search_ratings"]] == [[1, 90], [1, 50]]
    assert run.config["elo"]["weak_searches"] == [(1, 90), (1, 50)]
    assert set(run.logged[-1][0]) == {
        "elo/search_1",
        "elo/weak_search_1_90",
        "elo/weak_search_1_50",
    }


def test_the_weak_search_ais_link_up_to_the_deepest_one_that_joins() -> None:
    # 랜덤 AI → 깊이 1 의 90%·50% → 깊이 1 → 깊이 2 의 10% → 깊이 2.
    to_one = [(-190, 0), (-150, -190), (-1, -150)]

    assert rate.weak_search_pairs([1]) == to_one
    assert rate.weak_search_pairs([1, 2, 3]) == [*to_one, (-210, -1), (-2, -210)]


def test_search_pairs_link_each_depth_to_random_the_shallower_depth_and_the_anchors() -> None:
    assert rate.search_pairs([1, 3], [5, 10]) == [
        (-1, 0),
        (5, -1),
        (10, -1),
        (-3, 0),
        (-3, -1),
        (5, -3),
        (10, -3),
    ]


def test_nano_has_no_search_ai(tmp_path: Path) -> None:
    """나노 군의에는 어느 깊이의 탐색 AI 보다 강한 완벽한 상대가 있다 (ADR-0010)."""
    save_generations(tmp_path, (1,))

    with pytest.raises(SystemExit):
        rate.main(
            ["--checkpoint-dir", str(tmp_path), "--search-depths", "1", "--wandb", "disabled"]
        )


def test_the_generations_play_with_the_chosen_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_generations(tmp_path, (1, 2))
    run = FakeRun()
    monkeypatch.setattr(rate, "start_wandb", lambda mode: run)
    methods: list[str] = []
    player = rate.checkpoint_player

    def recording(*args: Any, method: str = "puct", **kwargs: Any) -> Any:
        methods.append(method)
        return player(*args, method=method, **kwargs)

    monkeypatch.setattr(rate, "checkpoint_player", recording)

    arguments = ["--checkpoint-dir", str(tmp_path), "--device", "cpu", "--openings", "1"]
    assert rate.main([*arguments, "--simulations", "2", "--method", "gumbel"]) == 0

    assert methods == ["gumbel", "gumbel"]
    assert run.config["elo"]["method"] == "gumbel"
