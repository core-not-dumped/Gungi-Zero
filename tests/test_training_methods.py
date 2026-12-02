"""학습 방법 M1~M7 과 M9·M10·M12. 학습 루프와 한 세대의 학습(`train_steps`)에서 보이는 것만 본다."""

import math
import random
from collections.abc import Callable, Collection
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

from ai.checkpoint import checkpoint_path, load_resume
from ai.logger import MemoryLogger
from ai.network import AuxiliaryHeads, TrainingOutputs
from ai.resnet import ResNet, ResNetConfig
from ai.self_play import SelfPlayConfig, SparsePolicy, TrainingSample
from ai.training import TrainingConfig, seed_everything, surprise_weights, train, train_steps
from ai.weight_average import WeightAverage
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import GUMBEL, TICTACTOE_SELF_PLAY
from tests.stub_networks import Everything, PerBoardModule


def small_config(**changes: Any) -> TrainingConfig:
    config = TrainingConfig(
        self_play=SelfPlayConfig(4, gumbel=GUMBEL),
        episodes_per_generation=3,
        buffer_generations=2,
        steps_per_generation=1,
        batch_size=64,
    )
    return replace(config, **changes)


class FixedNetwork(torch.nn.Module):
    """행동 3개의 게임. 머리마다 정한 값을 낸다. 가치는 늘 0 이다."""

    def __init__(self, auxiliary: AuxiliaryHeads) -> None:
        super().__init__()
        self.auxiliary = auxiliary
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.training_outputs(boards)
        return outputs.policy, outputs.value

    def training_outputs(self, boards: torch.Tensor) -> TrainingOutputs:
        zero = self.weight * 0
        batch = len(boards)

        def rows(*values: float) -> torch.Tensor:
            return zero + torch.tensor(values).repeat(batch, 1)

        return TrainingOutputs(
            policy=rows(0.0, 0.0, 0.0),
            value=zero + torch.zeros(batch),
            # 셋째는 불법수다. 가리지 않으면 확률이 모두 여기로 간다. 나머지는 1/4, 3/4 다.
            soft_policy=rows(0.0, math.log(3), 100.0) if self.auxiliary.soft_policy else None,
            # 1/8, 2/8, 5/8
            opponent_policy=(
                rows(0.0, math.log(2), math.log(5)) if self.auxiliary.opponent_policy else None
            ),
            short_values=rows(0.5, -0.5) if self.auxiliary.short_values else None,
        )


def sample(policy: tuple[float, float, float] = (0.5, 0.5, 0.0), **extras: Any) -> TrainingSample:
    """첫째·둘째 행동만 합법인 국면."""
    return TrainingSample(
        np.zeros((1, 1, 1), dtype=np.float32),
        np.array([True, True, False]),
        np.array(policy, dtype=np.float32),
        extras.pop("value", 1.0),
        extras.pop("move_number", 0),
        **extras,
    )


def losses_of(samples: list[TrainingSample], **changes: Any) -> dict[str, float]:
    config = small_config(**changes)
    network = FixedNetwork(config.auxiliary_heads)
    optimizer = torch.optim.Adam(network.parameters())
    [losses] = train_steps(network, optimizer, samples, config, random.Random(0), "cpu")
    return losses


def test_without_the_methods_only_the_policy_and_the_value_are_learned() -> None:
    losses = losses_of([sample()])

    assert losses == pytest.approx(
        {"total": math.log(2) + 1.0, "policy": math.log(2), "value": 1.0}
    )


def test_the_soft_policy_learns_the_fourth_root_of_the_target_over_legal_moves() -> None:
    # 16/17 과 1/17 의 4제곱근은 2 : 1 이다.
    losses = losses_of([sample((16 / 17, 1 / 17, 0.0))], soft_policy_weight=8.0)

    expected = -(2 / 3 * math.log(1 / 4) + 1 / 3 * math.log(3 / 4))
    assert losses["soft_policy"] == pytest.approx(expected)
    assert losses["total"] == pytest.approx(losses["policy"] + losses["value"] + 8 * expected)


def reply(*indices: int) -> SparsePolicy:
    probabilities = np.full(len(indices), 1 / len(indices), dtype=np.float32)
    return SparsePolicy(np.array(indices, dtype=np.int32), probabilities)


def test_the_opponent_policy_is_not_masked_and_skips_the_last_sample() -> None:
    # 셋째 행동은 지금 국면의 불법수지만 상대의 수로는 배운다.
    samples = [sample(opponent_policy=reply(2)), sample(opponent_policy=None)]

    losses = losses_of(samples, opponent_policy_weight=0.15)

    expected = -math.log(5 / 8)
    assert losses["opponent_policy"] == pytest.approx(expected)
    assert losses["total"] == pytest.approx(losses["policy"] + losses["value"] + 0.15 * expected)


def test_the_opponent_policy_learns_every_stored_move() -> None:
    losses = losses_of([sample(opponent_policy=reply(0, 2))], opponent_policy_weight=1.0)

    assert losses["opponent_policy"] == pytest.approx(-(math.log(1 / 8) + math.log(5 / 8)) / 2)


def test_a_batch_of_last_samples_has_no_opponent_loss() -> None:
    losses = losses_of([sample()], opponent_policy_weight=0.15)

    assert "opponent_policy" not in losses
    assert losses["total"] == pytest.approx(losses["policy"] + losses["value"])


def test_each_short_value_has_its_own_squared_error() -> None:
    losses = losses_of(
        [sample(short_values=(1.0, 1.0))], short_value_weight=0.6, short_value_horizons=(3.0, 10.0)
    )

    # (0.5 - 1)^2 와 (-0.5 - 1)^2
    assert losses["short_value_3"] == pytest.approx(0.25)
    assert losses["short_value_10"] == pytest.approx(2.25)
    assert losses["total"] == pytest.approx(losses["policy"] + losses["value"] + 0.6 * 2.5)


@pytest.mark.parametrize(
    ("result", "mix", "loss"),
    # 신경망의 가치가 0 이라 손실은 타깃의 제곱이다. 탐색 가치는 0.2 다.
    [
        (1.0, 0.0, 1.0),
        (1.0, 0.25, 0.64),  # 0.75 + 0.05
        (0.0, 0.25, 0.0025),  # 0.05
        (-1.0, 0.25, 0.49),  # -0.75 + 0.05
        (-1.0, 1.0, 0.04),
    ],
)
def test_the_value_target_mixes_the_result_with_the_search_value(
    result: float, mix: float, loss: float
) -> None:
    learned = sample(value=result, search_value=0.2)

    assert losses_of([learned], value_mix=mix)["value"] == pytest.approx(loss)
    # 저장한 최종 결과는 그대로다.
    assert learned.value == result


def test_training_steps_do_not_skip_a_head_the_network_lacks() -> None:
    network = FixedNetwork(AuxiliaryHeads())
    optimizer = torch.optim.Adam(network.parameters())

    with pytest.raises(ValueError, match="보조 머리"):
        train_steps(
            network,
            optimizer,
            [sample()],
            small_config(soft_policy_weight=8.0),
            random.Random(0),
            "cpu",
        )


def run(
    directory: Path,
    config: TrainingConfig,
    *,
    network: torch.nn.Module | None = None,
    generations: int = 1,
    resume: bool = False,
    start_position: Callable[[random.Random], Any] | None = None,
    excluded_starts: Collection[Any] = (),
) -> MemoryLogger:
    """틱택토를 학습한다. 신경망을 주지 않으면 설정에 맞는 작은 ResNet 이다."""
    game = TicTacToe()
    seed_everything(0)
    if network is None:
        network = ResNet(
            game.tensor_shape, game.action_space_size, ResNetConfig(1, 4), config.auxiliary_heads
        )
    logger = MemoryLogger()
    train(
        game,
        network,
        config,
        generations=generations,
        logger=logger,
        end_reason=lambda position: "end",
        checkpoint_dir=directory,
        seed=0,
        resume=resume,
        start_position=start_position,
        excluded_starts=excluded_starts,
    )
    return logger


def weights(directory: Path, generation: int) -> dict[str, torch.Tensor]:
    return torch.load(checkpoint_path(directory, generation), weights_only=True)


def raw_weights(directory: Path) -> dict[str, torch.Tensor]:
    raw = load_resume(directory).raw_weights
    assert raw is not None
    return raw


def same(one: dict[str, torch.Tensor], other: dict[str, torch.Tensor]) -> bool:
    return one.keys() == other.keys() and all(torch.equal(one[name], other[name]) for name in one)


def test_unused_heads_of_the_network_do_not_stop_the_training() -> None:
    network = FixedNetwork(AuxiliaryHeads(soft_policy=True))
    optimizer = torch.optim.Adam(network.parameters())

    [losses] = train_steps(network, optimizer, [sample()], small_config(), random.Random(0), "cpu")

    assert losses.keys() == {"total", "policy", "value"}


# --- M5: 놀란 국면 -------------------------------------------------------------------------------


def test_half_of_the_weight_follows_the_surprise_of_the_game() -> None:
    # 평균 2. 0.5 + 0.5 x (0, 1, 2)
    samples = [sample(surprise=surprise) for surprise in (0.0, 2.0, 4.0)]

    assert surprise_weights(samples, 0.5) == pytest.approx([0.5, 1.0, 1.5])


def test_a_game_without_surprise_is_learned_evenly() -> None:
    assert surprise_weights([sample(surprise=0.0)] * 3, 0.5) == [1.0, 1.0, 1.0]


def test_a_heavier_sample_is_drawn_more_often() -> None:
    config = small_config(batch_size=4000)
    network = FixedNetwork(config.auxiliary_heads)
    optimizer = torch.optim.Adam(network.parameters())
    # 가치 0 인 신경망의 가치 손실은 value 가 1 인 샘플의 비율이다.
    samples = [sample(value=1.0), sample(value=0.0)]

    [losses] = train_steps(
        network, optimizer, samples, config, random.Random(0), "cpu", weights=[3.0, 1.0]
    )

    assert losses["value"] == pytest.approx(0.75, abs=0.03)


class RecordingNetwork(torch.nn.Module):
    """균등 정책과 가치 0. 배운 판을 남긴다."""

    def __init__(self, action_space_size: int) -> None:
        super().__init__()
        self._actions = action_space_size
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.learned: list[torch.Tensor] = []

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training:
            self.learned.append(boards.clone())
        zero = self.weight * 0
        return zero + torch.zeros(len(boards), self._actions), zero + torch.zeros(len(boards))


def stones_learned(directory: Path, fraction: float) -> float:
    """배운 판에 놓인 돌의 평균 개수. 균등한 신경망의 탐색은 승부가 보이는 뒤쪽에서 놀란다."""
    network = RecordingNetwork(TicTacToe().action_space_size)
    config = small_config(surprise_fraction=fraction, episodes_per_generation=20, batch_size=2000)
    run(directory, config, network=network)
    [boards] = network.learned
    return boards.sum(dim=(1, 2, 3)).mean().item()


def test_the_loop_learns_the_surprising_positions_more(tmp_path: Path) -> None:
    surprised, even = stones_learned(tmp_path / "s", 1.0), stones_learned(tmp_path / "e", 0.0)

    assert surprised > even + 0.5


def test_the_weights_are_measured_against_their_own_generation(tmp_path: Path) -> None:
    """2세대는 한 칸만 남은 판에서만 시작해 놀란 정도가 0 이다. 1세대의 평균에 대면 하나도 뽑히지
    않지만, 자기 세대에 대면 고르게(무게 1) 뽑힌다. 3세대에는 1세대가 버퍼에서 빠진다."""
    game = TicTacToe()
    nearly_full = game.initial_position()
    for index in (0, 1, 2, 4, 3, 5, 7, 6):
        nearly_full = game.apply_move(nearly_full, game.move_from_action_index(index))
    starts = iter([None] * 3 + [nearly_full] * 6)
    network = RecordingNetwork(game.action_space_size)
    config = small_config(surprise_fraction=1.0, batch_size=4000)

    logger = run(
        tmp_path,
        config,
        network=network,
        generations=3,
        start_position=lambda rng: next(starts) or game.initial_position(),
    )

    sizes = [metrics["replay_buffer/samples"] for _, metrics in logger.records]
    assert sizes[1] == sizes[0] + 3
    assert sizes[2] == 6
    board = torch.from_numpy(game.encode(nearly_full))
    _, second, third = network.learned
    share = (second == board).flatten(1).all(dim=1).float().mean().item()
    assert share == pytest.approx(3 / sizes[1], abs=0.03)
    assert bool((third == board).all())


def test_the_weights_are_measured_against_their_own_game(tmp_path: Path) -> None:
    """한 칸만 남은 판에서 시작한 대국은 놀란 정도가 0 이다. 세대의 평균에 대면 하나도 뽑히지
    않지만, 자기 대국에 대면 무게 1 로 뽑힌다."""
    game = TicTacToe()
    nearly_full = game.initial_position()
    for index in (0, 1, 2, 4, 3, 5, 7, 6):
        nearly_full = game.apply_move(nearly_full, game.move_from_action_index(index))
    starts = iter([None, nearly_full, nearly_full])
    network = RecordingNetwork(game.action_space_size)

    logger = run(
        tmp_path,
        small_config(surprise_fraction=1.0, batch_size=4000),
        network=network,
        start_position=lambda rng: next(starts) or game.initial_position(),
    )

    size = logger.records[0][1]["replay_buffer/samples"]
    [learned] = network.learned
    board = torch.from_numpy(game.encode(nearly_full))
    share = (learned == board).flatten(1).all(dim=1).float().mean().item()
    assert share == pytest.approx(2 / size, abs=0.03)


def test_the_surprise_needs_the_gumbel_search() -> None:
    with pytest.raises(ValueError, match="Gumbel"):
        small_config(self_play=TICTACTOE_SELF_PLAY, surprise_fraction=0.5)


# --- M6: 학습률 ----------------------------------------------------------------------------------


def learning_rates(logger: MemoryLogger) -> list[float]:
    return [metrics["training/learning_rate"] for _, metrics in logger.records]


DECAYED = small_config(
    learning_rate=0.01,
    learning_rate_decay_generations=4,
    learning_rate_final_fraction=0.2,
    checkpoint_every=2,
    buffer_generations=1,
)
# 0.002 + 0.008 x (1 + cos(π p)) / 2 이고 p 는 0, 1/4, 1/2, 3/4, 1, 1 이다.
RATES = [0.01, 0.0088284271, 0.006, 0.0031715729, 0.002, 0.002]


def test_the_learning_rate_falls_along_a_cosine_and_stays(tmp_path: Path) -> None:
    assert learning_rates(run(tmp_path, DECAYED, generations=6)) == pytest.approx(RATES)


def test_the_learning_rate_is_the_same_when_resumed_or_lengthened(tmp_path: Path) -> None:
    whole = run(tmp_path / "whole", DECAYED, generations=6)
    short = run(tmp_path / "resumed", DECAYED, generations=2)
    rest = run(tmp_path / "resumed", DECAYED, generations=6, resume=True)

    assert learning_rates(short) + learning_rates(rest) == learning_rates(whole)
    assert same(weights(tmp_path / "whole", 6), weights(tmp_path / "resumed", 6))


def test_the_optimizer_uses_the_lowered_rate(tmp_path: Path) -> None:
    """Adam 이 한 스텝에 움직이는 거리는 학습률에 비례한다."""
    moved = []
    for name, generations in (("constant", 0), ("lowered", 1)):
        config = replace(
            DECAYED,
            learning_rate_decay_generations=generations,
            learning_rate_final_fraction=1e-6,
            checkpoint_every=1,
        )
        run(tmp_path / name, config, generations=2)
        first, second = weights(tmp_path / name, 1), weights(tmp_path / name, 2)
        moved.append((second["body.0.0.weight"] - first["body.0.0.weight"]).abs().max().item())

    assert moved[0] > 1e-3
    assert moved[1] < 1e-6


def test_without_the_decay_the_rate_is_constant(tmp_path: Path) -> None:
    logger = run(tmp_path, small_config(learning_rate=0.01), generations=2)

    assert learning_rates(logger) == [0.01, 0.01]


# --- M7: 가중치 평균 -----------------------------------------------------------------------------


def copied(network: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in network.state_dict().items()}


def test_every_step_moves_the_average_including_the_batch_norm() -> None:
    game = TicTacToe()
    torch.manual_seed(0)
    network = ResNet(game.tensor_shape, game.action_space_size, ResNetConfig(1, 4))
    generator = np.random.default_rng(0)
    samples = [
        TrainingSample(
            generator.random(game.tensor_shape, dtype=np.float32),
            np.ones(9, dtype=bool),
            np.full(9, 1 / 9, dtype=np.float32),
            1.0,
            0,
        )
        for _ in range(8)
    ]
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    average = WeightAverage(network, 0.28)
    states = [copied(network)]
    for _ in range(3):
        train_steps(
            network,
            optimizer,
            samples,
            small_config(),
            random.Random(0),
            "cpu",
            after_step=average.update,
        )
        states.append(copied(network))

    averaged = average.network.state_dict()
    assert any(not tensor.is_floating_point() for tensor in averaged.values())
    for name, tensor in averaged.items():
        zero, one, two, three = (state[name] for state in states)
        if tensor.is_floating_point():
            # 남기는 비율은 2/11, 3/12 = 1/4 이고, 셋째 4/13 은 0.28 보다 커서 0.28 이다.
            first = 2 / 11 * zero + 9 / 11 * one
            second = first / 4 + two * 3 / 4
            torch.testing.assert_close(tensor, 0.28 * second + 0.72 * three)
        else:
            assert torch.equal(tensor, three)
    assert not same(dict(averaged), states[-1])


def test_the_average_counts_the_steps_of_a_resumed_run() -> None:
    network = torch.nn.Linear(1, 1)
    start = copied(network)["weight"]
    average = WeightAverage(network, 0.9, steps=2)
    with torch.no_grad():
        network.weight += 1.0

    average.update()

    # 셋째 스텝이라 남기는 비율은 4/13 이다.
    torch.testing.assert_close(average.network.state_dict()["weight"], start + 9 / 13)


AVERAGED = small_config(weight_average_decay=0.9, steps_per_generation=3)


def test_the_checkpoint_holds_the_average_and_resume_holds_the_raw_weights(tmp_path: Path) -> None:
    game = TicTacToe()
    network = ResNet(game.tensor_shape, game.action_space_size, ResNetConfig(1, 4))

    run(tmp_path, AVERAGED, network=network, generations=2)

    assert not same(raw_weights(tmp_path), weights(tmp_path, 2))
    # 학습이 끝난 신경망은 마지막 세대다.
    assert same(network.state_dict(), weights(tmp_path, 2))


def test_the_average_does_not_change_how_the_first_generation_is_trained(tmp_path: Path) -> None:
    run(tmp_path / "plain", replace(AVERAGED, weight_average_decay=0.0))
    run(tmp_path / "average", AVERAGED)

    assert same(raw_weights(tmp_path / "average"), weights(tmp_path / "plain", 1))
    assert load_resume(tmp_path / "plain").raw_weights is None


def test_a_resumed_run_continues_the_average_and_the_raw_weights(tmp_path: Path) -> None:
    config = replace(AVERAGED, buffer_generations=1, checkpoint_every=2)
    run(tmp_path / "whole", config, generations=4)
    run(tmp_path / "resumed", config, generations=2)
    run(tmp_path / "resumed", config, generations=4, resume=True)

    assert same(weights(tmp_path / "whole", 4), weights(tmp_path / "resumed", 4))
    assert same(raw_weights(tmp_path / "whole"), raw_weights(tmp_path / "resumed"))


class WeightSpy(torch.nn.Module):
    """평가할 때의 가중치를 클래스에 남긴다. 복사한 신경망이 둔 것도 보인다."""

    played: ClassVar[list[float]] = []

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            self.played.append(self.weight.item())
        return self.weight * 0 + torch.zeros(len(boards), 9), self.weight.repeat(len(boards)) * 0.1


def test_the_self_play_uses_the_average(tmp_path: Path) -> None:
    WeightSpy.played.clear()
    config = small_config(weight_average_decay=0.9, learning_rate=0.1, weight_decay=0.0)

    run(tmp_path, config, network=WeightSpy(), generations=2)

    first, second = dict.fromkeys(WeightSpy.played)
    assert first == 1.0
    assert second == pytest.approx(weights(tmp_path, 1)["weight"].item())
    # 한 스텝이 가중치를 약 0.1 움직이고, 첫 스텝의 평균은 그 9/11 만 움직인다.
    assert abs(second - 1.0) == pytest.approx(0.1 * 9 / 11, rel=0.05)
    raw, averaged = raw_weights(tmp_path)["weight"], weights(tmp_path, 2)["weight"]
    assert abs((raw - averaged).item()) > 1e-3


def test_the_workers_play_with_the_average_too(tmp_path: Path) -> None:
    """판마다 답이 정해진 신경망이라, 작업자가 같은 가중치로 두어야 같은 세대가 나온다."""
    config = replace(AVERAGED, learning_rate=0.5, weight_average_decay=0.5)
    for workers in (1, 2):
        run(
            tmp_path / str(workers),
            replace(config, self_play_workers=workers),
            network=PerBoardModule(9),
            generations=3,
        )

    assert same(weights(tmp_path / "1", 3), weights(tmp_path / "2", 3))
    assert same(raw_weights(tmp_path / "1"), raw_weights(tmp_path / "2"))


# --- M9·M10·M12: 자가 대국 ------------------------------------------------------------------------


def test_each_generation_searches_as_often_as_its_number_says(tmp_path: Path) -> None:
    self_play = SelfPlayConfig(
        50, gumbel=GUMBEL, simulations_generations=2, simulations_start=2, simulations_end=6
    )
    config = small_config(self_play=self_play, checkpoint_every=2)
    two_workers = run(tmp_path / "two", replace(config, self_play_workers=2), generations=4)

    whole = run(tmp_path / "whole", config, generations=4)
    run(tmp_path / "resumed", config, generations=2)
    rest = run(tmp_path / "resumed", config, generations=4, resume=True)

    used = [metrics["self_play/simulations_mean"] for _, metrics in whole.records]
    assert used == [2, 4, 6, 6]
    assert [metrics["self_play/simulations_mean"] for _, metrics in two_workers.records] == used
    assert [metrics["self_play/simulations_mean"] for _, metrics in rest.records] == [6, 6]


def split_config(fraction: float) -> TrainingConfig:
    self_play = SelfPlayConfig(
        50,
        gumbel=GUMBEL,
        full_search_fraction=fraction,
        full_simulations=10,
        fast_simulations=2,
    )
    return small_config(self_play=self_play, episodes_per_generation=10)


def test_the_mean_of_the_split_searches_is_logged(tmp_path: Path) -> None:
    logger = run(tmp_path, split_config(0.5))

    [(_, metrics)] = logger.records
    moves = round(metrics["self_play/length_mean"] * 10)
    full = metrics["replay_buffer/samples"]
    assert 0 < full < moves
    assert metrics["self_play/simulations_mean"] == pytest.approx(2 + 8 * full / moves)


def test_a_generation_without_samples_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="학습 샘플이 하나도 없다"):
        run(tmp_path, split_config(1e-12))


REGRET = small_config(
    self_play=SelfPlayConfig(8, gumbel=GUMBEL),
    episodes_per_generation=8,
    regret_start_fraction=0.5,
    regret_buffer_size=12,
)


def test_games_start_from_the_wrong_positions_once_there_are_some(tmp_path: Path) -> None:
    logger = run(tmp_path, REGRET, generations=4)

    starts = [metrics["regret_buffer/starts"] for _, metrics in logger.records]
    assert starts[0] == 0
    assert 0 < sum(starts) < 24
    assert all(0 <= count <= 8 for count in starts)
    sizes = [metrics["regret_buffer/positions"] for _, metrics in logger.records]
    assert 0 < sizes[0] <= 8
    assert sizes[-1] <= 12
    assert all(0 <= metrics["regret_buffer/regret_mean"] <= 4 for _, metrics in logger.records)


def test_without_the_method_nothing_about_the_buffer_is_logged(tmp_path: Path) -> None:
    logger = run(tmp_path, replace(REGRET, regret_start_fraction=0.0))

    [(_, metrics)] = logger.records
    assert not [name for name in metrics if name.startswith("regret_buffer/")]


def test_excluded_positions_never_enter_the_buffer(tmp_path: Path) -> None:
    logger = run(tmp_path, REGRET, generations=3, excluded_starts=Everything())

    for _, metrics in logger.records:
        assert metrics["regret_buffer/starts"] == 0
        assert metrics["regret_buffer/positions"] == 0


def test_the_buffer_does_not_depend_on_the_number_of_workers(tmp_path: Path) -> None:
    records = []
    for workers in (1, 2):
        logger = run(
            tmp_path / str(workers),
            replace(REGRET, self_play_workers=workers),
            network=PerBoardModule(9),
            generations=3,
        )
        records.append(logger.records)

    assert records[0] == records[1]
    assert same(weights(tmp_path / "1", 3), weights(tmp_path / "2", 3))


def test_the_buffer_is_empty_again_after_a_resume(tmp_path: Path) -> None:
    run(tmp_path, REGRET, generations=2)
    logger = run(tmp_path, REGRET, generations=3, resume=True)

    [(step, metrics)] = logger.records
    assert (step, metrics["regret_buffer/starts"]) == (3, 0)


def test_the_regret_needs_the_gumbel_search() -> None:
    with pytest.raises(ValueError, match="Gumbel"):
        small_config(self_play=TICTACTOE_SELF_PLAY, regret_start_fraction=0.5)


# --- 설정과 신경망 -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"soft_policy_weight": -1.0},
        {"opponent_policy_weight": math.nan},
        {"short_value_weight": math.inf},
        {"short_value_horizons": ()},
        {"short_value_horizons": (0.5,)},
        {"short_value_horizons": (3.0, 3.0)},
        {"value_mix": 1.1},
        {"value_mix": -0.1},
        {"surprise_fraction": 1.1},
        {"learning_rate_decay_generations": -1},
        {"learning_rate_final_fraction": 0.0},
        {"learning_rate_final_fraction": 1.1},
        {"weight_average_decay": 1.0},
        {"weight_average_decay": -0.1},
        {"regret_start_fraction": -0.1},
        {"regret_start_fraction": 1.1},
        {"regret_buffer_size": 0},
        {"regret_temperature": 0.0},
        {"regret_temperature": math.inf},
        {"regret_update": -0.1},
        {"regret_update": 1.1},
    ],
    ids=str,
)
def test_a_value_out_of_its_range_is_rejected(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        small_config(**changes)


def test_a_network_without_the_heads_is_rejected_before_playing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="보조 머리"):
        run(tmp_path, small_config(soft_policy_weight=8.0), network=RecordingNetwork(9))
    assert not list(tmp_path.iterdir())


def test_each_loss_is_logged_by_itself(tmp_path: Path) -> None:
    logger = run(
        tmp_path,
        small_config(soft_policy_weight=8.0, opponent_policy_weight=0.15, short_value_weight=0.6),
    )

    [(_, metrics)] = logger.records
    assert {name for name in metrics if name.startswith("loss/")} == {
        "loss/total",
        "loss/policy",
        "loss/value",
        "loss/soft_policy",
        "loss/opponent_policy",
        "loss/short_value_3",
        "loss/short_value_10",
    }
