"""자가 대국의 작업자 프로세스. 작업자 수가 대국과 학습 샘플을 바꾸지 않는지 본다 (ADR-0008)."""

import multiprocessing
import random
from dataclasses import replace

import pytest
import torch

from ai.regret import RegretBuffer, RegretStarts
from ai.self_play import SelfPlayConfig
from ai.training import TrainingConfig, draw_games
from ai.workers import SelfPlayWorkers
from games.mini_gungi import Gungi
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import GUMBEL, NANO_GUNGI_SELF_PLAY, TICTACTOE_SELF_PLAY
from tests.stub_networks import FailingModule, PerBoardModule
from tests.test_batched import assert_same

NANO = Gungi(NANO_GUNGI)


def config(self_play: SelfPlayConfig, **changes) -> TrainingConfig:
    base = TrainingConfig(
        self_play=replace(self_play, simulations=8),
        episodes_per_generation=1,
        buffer_generations=1,
        steps_per_generation=1,
        batch_size=1,
        parallel_games=3,
    )
    return replace(base, **changes)


def nano_games() -> list:
    start = NANO.initial_position()
    later = NANO.apply_move(start, NANO.legal_moves(start)[0])
    return [(seed, [None, later][seed % 2]) for seed in range(7)]


@pytest.mark.parametrize("self_play", [NANO_GUNGI_SELF_PLAY, SelfPlayConfig(8, gumbel=GUMBEL)])
@pytest.mark.parametrize("cache", [0, 10_000])
def test_two_workers_play_the_same_games_as_one(cache: int, self_play: SelfPlayConfig) -> None:
    network = PerBoardModule(NANO.action_space_size).eval()
    settings = config(self_play, evaluation_cache=cache)
    games = nano_games()

    with SelfPlayWorkers(NANO, network, settings) as alone:
        expected, alone_stats = alone.play(games)
    with SelfPlayWorkers(NANO, network, replace(settings, self_play_workers=2)) as two:
        played, two_stats = two.play(games)

    assert len(played) == len(games)
    for one, other in zip(expected, played, strict=True):
        assert_same(one, other)
    # 묻는 판은 작업자 수와 상관없다. 답 기억은 작업자마다 따로라 평가하는 판은 달라질 수 있다.
    assert two_stats.asked == alone_stats.asked
    if not cache:
        assert two_stats.evaluated == alone_stats.evaluated


def test_two_workers_leave_the_same_extras_of_the_training_methods() -> None:
    network = PerBoardModule(NANO.action_space_size).eval()
    settings = config(
        SelfPlayConfig(8, gumbel=GUMBEL),
        soft_policy_weight=8.0,
        opponent_policy_weight=0.15,
        short_value_weight=0.6,
        value_mix=0.25,
        surprise_fraction=0.5,
    )
    games = nano_games()

    with SelfPlayWorkers(NANO, network, settings) as alone:
        expected, _ = alone.play(games)
    with SelfPlayWorkers(NANO, network, replace(settings, self_play_workers=2)) as two:
        played, _ = two.play(games)

    for one, other in zip(expected, played, strict=True):
        assert_same(one, other)
    samples = [sample for result in expected for sample in result.samples]
    assert any(sample.opponent_policy is not None for sample in samples)
    assert all(len(sample.short_values) == 2 for sample in samples)
    assert all(sample.search_value is not None for sample in samples)
    assert all(sample.surprise is not None for sample in samples)


@pytest.mark.parametrize(
    "changes",
    [
        {"gumbel_exploration_moves": 3},
        {"full_search_fraction": 0.5, "full_simulations": 8, "fast_simulations": 3},
        {
            "gumbel_exploration_moves": 3,
            "full_search_fraction": 0.5,
            "full_simulations": 8,
            "fast_simulations": 3,
        },
    ],
    ids=["M11", "M12", "M11+M12"],
)
def test_two_workers_play_the_same_games_with_the_self_play_methods(changes: dict) -> None:
    network = PerBoardModule(NANO.action_space_size).eval()
    settings = config(
        SelfPlayConfig(8, gumbel=GUMBEL, **changes),
        opponent_policy_weight=0.15,
        short_value_weight=0.6,
    )
    games = nano_games()

    with SelfPlayWorkers(NANO, network, settings) as alone:
        expected, _ = alone.play(games)
    with SelfPlayWorkers(NANO, network, replace(settings, self_play_workers=2)) as two:
        played, _ = two.play(games)

    for one, other in zip(expected, played, strict=True):
        assert_same(one, other)


def test_two_workers_play_the_same_games_from_the_wrong_positions() -> None:
    """보관함의 국면은 지나온 길을 담은 채 작업자로 간다. 두 세대의 대국과 샘플을 비교한다."""
    network = PerBoardModule(NANO.action_space_size).eval()
    settings = config(SelfPlayConfig(8, gumbel=GUMBEL))
    played = []
    for workers in (1, 2):
        starts = RegretStarts(
            NANO,
            RegretBuffer(size=5, temperature=0.1, update=0.5),
            fraction=1.0,
            otherwise=None,
        )
        rng = random.Random(0)
        with SelfPlayWorkers(
            NANO, network, replace(settings, self_play_workers=workers)
        ) as playing:
            for _ in range(2):
                games = draw_games(rng, 6, starts.choose)
                results, _ = playing.play(games)
                starts.learn(results)
                played.append(results)
            # 둘째 세대는 모두 보관함의 국면에서 시작했고, 초기 국면이 아닌 것이 있다.
            assert all(start is not None for _, start in games)
            assert any(start != NANO.initial_position() for _, start in games)

    for expected, other in ((played[0], played[2]), (played[1], played[3])):
        for one, two in zip(expected, other, strict=True):
            assert_same(one, two)


def test_the_workers_search_as_often_as_each_generation_says() -> None:
    network = PerBoardModule(NANO.action_space_size).eval()
    settings = config(SelfPlayConfig(8, gumbel=GUMBEL))
    games = nano_games()

    with (
        SelfPlayWorkers(NANO, network, settings) as alone,
        SelfPlayWorkers(NANO, network, replace(settings, self_play_workers=2)) as two,
    ):
        for simulations in (2, 5, None):
            expected, _ = alone.play(games, simulations=simulations)
            played, _ = two.play(games, simulations=simulations)
            for one, other in zip(expected, played, strict=True):
                assert_same(one, other)
                assert one.simulations == (simulations or 8) * len(one.episode.moves)


def test_the_workers_play_with_the_weights_of_each_generation() -> None:
    game = TicTacToe()
    network = PerBoardModule(game.action_space_size).eval()
    settings = config(replace(TICTACTOE_SELF_PLAY, exploration_moves=0), self_play_workers=2)

    first_moves = []
    with SelfPlayWorkers(game, network, settings) as workers:
        for favoured in (0, 8):
            with torch.no_grad():
                network.logits.zero_()
                network.logits[favoured] = 100.0
            [result], _ = workers.play([(0, None)])
            first_moves.append(game.action_index(result.episode.moves[0]))

    assert first_moves == [0, 8]


@pytest.mark.parametrize(
    ("network", "error"),
    [(FailingModule(), ValueError), (FailingModule(exit_code=3), RuntimeError)],
    ids=["exception", "exit"],
)
def test_a_failing_worker_stops_the_generation_and_leaves_no_process(network, error) -> None:
    settings = config(TICTACTOE_SELF_PLAY, self_play_workers=2)

    with pytest.raises(error), SelfPlayWorkers(TicTacToe(), network, settings) as workers:
        try:
            workers.play([(seed, None) for seed in range(4)])
        finally:
            # 멈춘 세대의 대국이 남아 있어 다시 두지 않는다.
            with pytest.raises(RuntimeError, match="멈춘 세대"):
                workers.play([(0, None)])

    assert multiprocessing.active_children() == []


def test_workers_are_closed_when_the_caller_stops() -> None:
    settings = config(TICTACTOE_SELF_PLAY, self_play_workers=2)
    network = PerBoardModule(TicTacToe().action_space_size)

    with (
        pytest.raises(KeyboardInterrupt),
        SelfPlayWorkers(TicTacToe(), network, settings) as workers,
    ):
        assert len(multiprocessing.active_children()) == 2
        raise KeyboardInterrupt

    assert multiprocessing.active_children() == []
    with pytest.raises(RuntimeError, match="닫힌"):
        workers.play([(0, None)])
