"""학습의 합성 루트. 남기는 설정, 기록, 체크포인트를 본다."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai.checkpoint import checkpoint_path, load_network
from ai.logger import MemoryLogger
from ai.network import AuxiliaryHeads
from ai.resnet import SPLIT_POLICY_HEADS, ResNetConfig
from games.mini_gungi import Gungi
from scripts.shared.setups import SETUPS, GameSetup, gungi_variant, with_method
from scripts.shared.training import config_hash, run
from scripts.train import main
from tests.solver_helpers import SMALL_NANO


def small(name: str) -> GameSetup:
    """실제 설정에서 크기만 줄인다."""
    setup = SETUPS[name]
    training = replace(
        setup.training,
        self_play=replace(setup.training.self_play, simulations=4),
        episodes_per_generation=2,
        steps_per_generation=2,
        batch_size=4,
    )
    # 시작 국면을 고르려면 도달 가능한 상태를 모두 돌아야 해서 여기서는 끈다.
    return replace(
        setup,
        network=ResNetConfig(blocks=1, channels=4),
        training=training,
        initial_start_fraction=1.0,
    )


def train_one_generation(name: str, directory: Path) -> MemoryLogger:
    logger = MemoryLogger()
    run(small(name), logger=logger, generations=1, checkpoint_dir=directory, seed=3)
    return logger


def test_the_nano_variant_is_recorded_as_it_is(tmp_path: Path) -> None:
    logger = train_one_generation("nano-gungi", tmp_path)

    assert logger.configuration["variant"] == {
        "width": 3,
        "height": 4,
        "max_tier": 2,
        "pieces": [
            {"kind": "GENERAL", "column": 2, "row": 1},
            {"kind": "MARSHAL", "column": 1, "row": 0},
            {"kind": "PAWN", "column": 2, "row": 0},
        ],
        "move_limit": 200,
        "repetition_limit": 3,
    }


def test_tictactoe_has_no_termination_limits(tmp_path: Path) -> None:
    logger = train_one_generation("tictactoe", tmp_path)

    assert logger.configuration["variant"] == {
        "width": 3,
        "height": 3,
        "max_tier": 1,
        "pieces": [],
        "move_limit": None,
        "repetition_limit": None,
    }


def test_the_middle_variant_is_recorded_with_its_hand_and_pieces() -> None:
    variant = SETUPS["middle-gungi"].variant

    assert (variant["width"], variant["move_limit"], len(variant["pieces"])) == (7, 300, 10)
    assert variant["hand"] == ["MAJOR_GENERAL", "LANCE", "RIDER"]
    # 신경망 입력의 순서다.
    assert variant["kinds"][:5] == ["MARSHAL", "GENERAL", "LANCE", "PAWN", "LIEUTENANT_GENERAL"]


def test_the_middle_game_trains_on_both_split_outputs_and_resumes(tmp_path: Path) -> None:
    setup = with_method(small("middle-gungi"), "gumbel")
    training = replace(
        setup.training,
        self_play_workers=1,
        soft_policy_weight=8.0,
        opponent_policy_weight=0.15,
        short_value_weight=0.6,
    )
    for head in SPLIT_POLICY_HEADS:
        chosen = replace(setup, training=training, initial_start_fraction=1.0)
        chosen = replace(chosen, network=ResNetConfig(1, 4, policy_head=head))
        directory = tmp_path / head
        run(chosen, logger=MemoryLogger(), generations=1, checkpoint_dir=directory, seed=0)
        logger = MemoryLogger()
        run(chosen, logger=logger, generations=2, checkpoint_dir=directory, seed=0, resume=True)

        assert [step for step, _ in logger.records] == [2]
        loaded = load_network(chosen.game, checkpoint_path(directory, 2))
        assert loaded.config.policy_head == head
        assert loaded.auxiliary == training.auxiliary_heads


def test_the_hyperparameters_are_recorded(tmp_path: Path) -> None:
    logger = train_one_generation("tictactoe", tmp_path)

    config = logger.configuration
    assert (config["game"], config["seed"], config["generations"]) == ("tictactoe", 3, 1)
    assert config["device"] == "cpu"
    assert config["network"] == {"blocks": 1, "channels": 4, "policy_head": "flat"}
    assert config["training"]["batch_size"] == 4
    assert config["training"]["self_play"]["root_noise"]["alpha"] == 1.8
    # wandb 가 받을 수 있는 값들이다.
    json.dumps(config)


@pytest.mark.parametrize(
    ("name", "reasons"),
    [
        ("tictactoe", {"LINE", "BOARD_FULL"}),
        ("nano-gungi", {"MARSHAL_CAPTURE", "NO_LEGAL_MOVES", "REPETITION", "MOVE_LIMIT"}),
    ],
)
def test_every_episode_is_counted_under_an_end_reason(
    name: str, reasons: set[str], tmp_path: Path
) -> None:
    [(_, metrics)] = train_one_generation(name, tmp_path).records

    prefix = "self_play/end_reason/"
    counted = {k.removeprefix(prefix): v for k, v in metrics.items() if k.startswith(prefix)}
    assert counted.keys() <= reasons
    assert sum(counted.values()) == 2


def test_the_command_runs_a_tictactoe_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))

    assert main(["--checkpoint-dir", str(tmp_path)]) == 0

    assert sorted(path.name for path in tmp_path.iterdir()) == ["generation-0001.pt", "resume.pt"]
    config, generation = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert config["game"] == "tictactoe"
    assert generation["step"] == 1
    assert "loss/total" in generation


def test_the_default_checkpoint_directory_is_new_for_each_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    monkeypatch.chdir(tmp_path)

    assert main([]) == 0
    assert main([]) == 0

    runs = list((tmp_path / "checkpoints").iterdir())
    assert len(runs) == 2


def test_the_nano_self_play_starts_from_a_quarter_initial_positions() -> None:
    assert SETUPS["nano-gungi"].initial_start_fraction == 0.25
    assert SETUPS["tictactoe"].initial_start_fraction == 1.0


@pytest.mark.parametrize("fraction", [1.0, 0.0])
def test_the_start_rule_is_recorded_and_injected(fraction: float, tmp_path: Path) -> None:
    """초기 국면에서 두 수 만에 지는 일이 없는 변형이라, 다른 국면에서 시작하면 길이가 달라진다."""
    setup = replace(
        small("nano-gungi"),
        game=Gungi(replace(SMALL_NANO, move_limit=2)),
        variant=gungi_variant(SMALL_NANO),
        # 설정의 `end_reason` 은 원래 게임의 것이다.
        end_reason=lambda position: "end",
        initial_start_fraction=fraction,
    )
    logger = MemoryLogger()

    run(setup, logger=logger, generations=1, checkpoint_dir=tmp_path, seed=3)

    assert logger.configuration["self_play_start"] == {"initial_fraction": fraction}
    [(_, metrics)] = logger.records
    # 수 제한이 2 라 초기 국면의 대국은 1~2 수이고, `ply` 1 에서 시작한 대국은 1 수다.
    if fraction == 1.0:
        assert metrics["self_play/length_max"] == 2
    else:
        assert metrics["self_play/length_max"] == 1


def test_the_command_resumes_where_the_last_checkpoint_left_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    assert main(["--checkpoint-dir", str(tmp_path)]) == 0
    capsys.readouterr()

    assert main(["--checkpoint-dir", str(tmp_path), "--generations", "3", "--resume"]) == 0

    names = sorted(path.name for path in tmp_path.glob("generation-*.pt"))
    assert names == ["generation-0001.pt", "generation-0002.pt", "generation-0003.pt"]
    config, *generations = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert config["resumed"] is True
    assert [generation["step"] for generation in generations] == [2, 3]


def test_the_command_refuses_to_resume_another_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    assert main(["--checkpoint-dir", str(tmp_path)]) == 0

    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path), "--generations", "2", "--resume", "--seed", "1"])
    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path), "--generations", "2"])
    with pytest.raises(SystemExit):
        main(["--generations", "2", "--resume"])


def test_the_device_and_the_generations_may_change_when_resuming() -> None:
    settings = {"game": "tictactoe", "seed": 0, "generations": 4, "device": "cpu"}

    assert config_hash(settings) == config_hash({**settings, "generations": 9, "device": "cuda"})
    assert config_hash(settings) != config_hash({**settings, "seed": 1})


def test_the_command_trains_with_the_chosen_method(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))

    assert main(["--checkpoint-dir", str(tmp_path), "--method", "gumbel"]) == 0

    config = json.loads(capsys.readouterr().out.splitlines()[0])
    assert config["training"]["self_play"]["gumbel"] is not None


def test_the_command_overrides_the_hyperparameters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    options = ["--checkpoint-dir", str(tmp_path), "--method", "gumbel"]
    overrides = ["--learning-rate", "0.0025", "--steps-per-generation", "3", "--simulations", "5"]
    overrides += ["--buffer-generations", "7", "--episodes-per-generation", "3", "--c-scale", "0.4"]
    overrides += ["--initial-start-fraction", "1.0", "--blocks", "2", "--channels", "8"]

    assert main([*options, *overrides, "--self-play-workers", "1"]) == 0

    config = json.loads(capsys.readouterr().out.splitlines()[0])
    training = config["training"]
    assert config["network"] == {"blocks": 2, "channels": 8, "policy_head": "flat"}
    assert training["learning_rate"] == 0.0025
    assert training["steps_per_generation"] == 3
    assert training["buffer_generations"] == 7
    assert training["episodes_per_generation"] == 3
    assert training["self_play_workers"] == 1
    assert training["self_play"]["simulations"] == 5
    assert training["self_play"]["gumbel"]["c_scale"] == 0.4
    assert config["self_play_start"]["initial_fraction"] == 1.0


def test_the_c_scale_override_leaves_the_evaluation_search_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.shared.hyperparameters import EVALUATION_GUMBEL, GUMBEL

    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))

    assert main(["--checkpoint-dir", str(tmp_path), "--method", "gumbel", "--c-scale", "0.4"]) == 0

    assert EVALUATION_GUMBEL.c_scale == GUMBEL.c_scale == 0.1


def test_the_command_refuses_a_c_scale_for_puct(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path), "--c-scale", "0.4"])
    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path), "--self-play-workers", "0"])


def test_the_command_resumes_with_the_same_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    options = ["--checkpoint-dir", str(tmp_path), "--method", "gumbel", "--c-scale", "0.4"]
    assert main(options) == 0

    with pytest.raises(SystemExit):
        main([*options[:-1], "0.25", "--generations", "2", "--resume"])
    assert main([*options, "--generations", "2", "--resume"]) == 0


# 6단계의 학습 방법을 모두 켜는 옵션.
METHODS = [
    *("--method", "gumbel"),
    *("--soft-policy-weight", "8"),
    *("--opponent-policy-weight", "0.15"),
    *("--short-value-weight", "0.6"),
    *("--short-value-horizons", "3,10"),
    *("--value-mix", "0.25"),
    *("--surprise-fraction", "0.5"),
    *("--learning-rate-decay-generations", "10"),
    *("--learning-rate-final-fraction", "0.1"),
    *("--weight-average-decay", "0.999"),
]


def test_the_command_trains_and_resumes_with_every_method(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    options = ["--checkpoint-dir", str(tmp_path), *METHODS]

    assert main(options) == 0

    config, generation = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    # 켠 방법의 계산이 바뀌면 올린다. 이어 하기가 앞뒤의 계산을 섞지 않게 한다.
    assert config["methods_version"] == 2
    training = config["training"]
    assert training["soft_policy_weight"] == 8
    assert training["opponent_policy_weight"] == 0.15
    assert training["short_value_weight"] == 0.6
    assert training["short_value_horizons"] == [3, 10]
    assert training["value_mix"] == 0.25
    assert training["surprise_fraction"] == 0.5
    assert training["learning_rate_decay_generations"] == 10
    assert training["learning_rate_final_fraction"] == 0.1
    assert training["weight_average_decay"] == 0.999
    assert generation["training/learning_rate"] == training["learning_rate"]
    assert {"loss/soft_policy", "loss/opponent_policy", "loss/short_value_3"} <= generation.keys()

    assert main([*options, "--generations", "2", "--resume"]) == 0

    loaded = load_network(SETUPS["tictactoe"].game, checkpoint_path(tmp_path, 2))
    assert loaded.auxiliary == AuxiliaryHeads(
        soft_policy=True, opponent_policy=True, short_values=2
    )


def test_the_command_refuses_to_resume_another_method_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))
    options = ["--checkpoint-dir", str(tmp_path), *METHODS]
    assert main(options) == 0

    with pytest.raises(SystemExit):
        main([*options, "--value-mix", "0.5", "--generations", "2", "--resume"])


@pytest.mark.parametrize(
    "options",
    [
        # PUCT 의 사전 확률에는 노이즈가 섞인다.
        ["--surprise-fraction", "0.5"],
        ["--value-mix", "2"],
        ["--short-value-horizons", "3,"],
        ["--short-value-horizons", "0.5"],
    ],
    ids=" ".join,
)
def test_the_command_refuses_a_wrong_method_value(
    options: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "tictactoe", small("tictactoe"))

    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path), *options])
    assert not list(tmp_path.iterdir())


def test_the_command_refuses_the_rust_engine_where_it_cannot_play(tmp_path: Path) -> None:
    for options in (["--game", "nano-gungi"], ["--game", "tictactoe", "--method", "gumbel"]):
        with pytest.raises(SystemExit):
            main(["--checkpoint-dir", str(tmp_path), *options, "--self-play-engine", "rust"])
    assert not list(tmp_path.iterdir())


def test_the_engine_is_part_of_the_resume_settings_but_not_the_default() -> None:
    def summary(**training) -> str:
        return config_hash({"training": {"batch_size": 4, **training}})

    # 엔진을 고르기 전에 저장한 학습도 기본(Python)으로 이을 수 있다.
    assert summary(self_play_engine="python") == summary()
    assert summary(self_play_engine="rust") != summary()


def test_the_precision_is_part_of_the_resume_settings_but_not_the_default() -> None:
    def summary(**training) -> str:
        return config_hash({"training": {"batch_size": 4, **training}})

    # 정밀도를 고르기 전에 저장한 학습도 기본(fp32)으로 이을 수 있다.
    assert summary(precision="fp32") == summary()
    assert summary(precision="bf16") != summary()
    assert summary(self_play_engine="python", precision="fp32") == summary()


def test_the_shape_of_the_policy_output_is_part_of_the_resume_settings_but_not_the_default() -> (
    None
):
    def summary(**network) -> str:
        return config_hash({"network": {"blocks": 4, **network}})

    # 모양을 고르기 전에 저장한 학습도 그때의 모양으로 이을 수 있다.
    assert summary(policy_head="flat") == summary()
    assert summary(policy_head="planes") != summary()


def test_the_command_chooses_the_shape_of_the_policy_output(tmp_path: Path) -> None:
    options = ["--game", "nano-gungi", "--policy-head", "products", "--blocks", "1"]
    small = ["--channels", "4", "--simulations", "2", "--episodes-per-generation", "1"]
    work = ["--steps-per-generation", "1", "--self-play-workers", "1"]
    starts = ["--initial-start-fraction", "1"]

    assert main(["--checkpoint-dir", str(tmp_path), *options, *small, *work, *starts]) == 0

    loaded = load_network(SETUPS["nano-gungi"].game, tmp_path / "generation-0001.pt")
    assert loaded.config.policy_head == "products"
    with pytest.raises(SystemExit):
        main(["--checkpoint-dir", str(tmp_path / "other"), "--policy-head", "unknown"])
