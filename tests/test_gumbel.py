"""Gumbel 탐색. 탐색 횟수, 고른 수, 방문 수, 정책 타깃만 본다.

손 계산의 기대값은 mctx(main, 2026-11-29 에 읽음)의 `qtransform_completed_by_mix_value`,
`gumbel_muzero_policy`, `seq_halving.get_sequence_of_considered_visits` 에서 옮겼다.
"""

import random
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch

from ai.gumbel import GumbelConfig, GumbelSearch, considered_visits
from ai.mcts import MCTS, RootNoise
from ai.self_play import SelfPlayConfig, play_self_play_episode
from games.base import Game, Player
from games.mini_gungi import Gungi
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import (
    EVALUATION_GUMBEL,
    GUMBEL,
    MINI_GUNGI_GUMBEL_C_SCALE,
)
from scripts.shared.overrides import apply_overrides
from scripts.shared.players import evaluation_search
from scripts.shared.setups import SETUPS, with_method
from tests.samples import dense_policy
from tests.stub_networks import UniformNetwork
from tests.test_mcts import (
    NANO_CAPTURE_OVER_REPETITION,
    TICTACTOE_BLOCK_THE_LOSS,
    TICTACTOE_WIN_IN_ONE,
    FavouringNetwork,
    Puzzle,
    position_of,
    root_value_cases,
    second_to_move,
)

# 평가처럼 노이즈를 끈 설정.
QUIET = EVALUATION_GUMBEL


class ConstantNetwork(UniformNetwork):
    """균등 정책, 모든 판의 가치가 `value` 다."""

    def __init__(self, game: Game, value: float) -> None:
        super().__init__(game.tensor_shape, game.action_space_size)
        self._value = value

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = super().__call__(boards)
        return logits, values + self._value


def search_for(
    game: Game,
    simulations: int,
    config: GumbelConfig = QUIET,
    *,
    seed: int | None = None,
    network=None,
) -> GumbelSearch:
    network = network or UniformNetwork(game.tensor_shape, game.action_space_size)
    return GumbelSearch(game, network, simulations=simulations, config=config, seed=seed)


# --- Sequential Halving 일정 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("considered", "simulations", "expected"),
    [
        # log2 8 = 3: 8개를 1번씩, 4개를 2번씩, 2개를 4번씩.
        (8, 24, [0] * 8 + [1] * 4 + [2] * 4 + [3, 3, 4, 4, 5, 5, 6, 6]),
        (4, 10, [0, 0, 0, 0, 1, 1, 2, 2, 3, 3]),
        (3, 5, [0, 0, 0, 1, 1]),
        (16, 2, [0, 0]),
        # 후보가 하나면 그 수만 방문한다.
        (1, 4, [0, 1, 2, 3]),
    ],
)
def test_the_schedule_is_the_one_of_mctx(considered: int, simulations: int, expected: list) -> None:
    assert considered_visits(considered, simulations) == tuple(expected)


def test_the_root_visits_follow_the_schedule() -> None:
    game = TicTacToe()
    # 합법수 9 개 중 후보 8 개, 탐색 24. 위 일정이면 2·2·4·8 개가 7·7·3·3·1·1·1·1 번이다.
    result = search_for(game, 24, replace(QUIET, considered=8)).search(game.initial_position())
    assert sorted(result.visits, reverse=True) == [7, 7, 3, 3, 1, 1, 1, 1, 0]


# --- 탐색 횟수 ---------------------------------------------------------------------------------


def three_left() -> tuple[Game, Any]:
    game = TicTacToe()
    return game, game.parse("""
     a   b   c
 3   ▲   ▽   ▲
 2   ▽   ▲   .
 1   .   ▽   .
차례: ▲   ply: 6
""")


def one_left() -> tuple[Game, Any]:
    game = TicTacToe()
    return game, game.parse("""
     a   b   c
 3   ▲   ▽   ▲
 2   ▲   ▽   ▽
 1   ▽   ▲   .
차례: ▲   ply: 8
""")


@pytest.mark.parametrize(
    ("position", "simulations"),
    [
        (three_left, 10),  # 합법수 3 < 후보 16
        (one_left, 20),  # 합법수 1
        (lambda: (TicTacToe(), TicTacToe().initial_position()), 3),  # 탐색 3 < 후보 9
        (lambda: (TicTacToe(), TicTacToe().initial_position()), 50),
        (second_to_move, 37),
    ],
    ids=["fewer-moves-than-candidates", "one-move", "fewer-simulations", "tictactoe", "nano"],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_the_visits_add_up_to_the_simulations(position, simulations: int, seed: int) -> None:
    game, root = position()
    result = search_for(game, simulations, GUMBEL, seed=seed).search(root)
    assert result.moves == game.legal_moves(root)
    assert sum(result.visits) == simulations


# --- 손 계산 -----------------------------------------------------------------------------------


def win_in_one_policy(value: float) -> dict[str, float]:
    """`TICTACTOE_WIN_IN_ONE` 의 5 수를 한 번씩 방문한 정책 타깃. 신경망의 가치는 늘 `value` 다."""
    game, position = position_of(TICTACTOE_WIN_IN_ONE)
    search = search_for(game, 5, network=ConstantNetwork(game, value))
    result = search.search(position)
    assert result.visits == (1,) * 5
    assert game.render_move(result.chosen) == "b2"
    return {
        game.render_move(move): float(
            result.policy[game.to_canonical_action_index(position, game.action_index(move))]
        )
        for move in result.moves
    }


def test_the_improved_policy_matches_a_hand_calculation() -> None:
    # b2 는 이겨 Q = 1, 나머지는 신경망 가치 0 이라 Q = 0. 정규화하면 그대로다.
    # sigma = (50 + 최대 방문 1) x 0.1 x Q = 5.1 Q. 사전 확률은 균등이다.
    policy = win_in_one_policy(0.0)
    win = np.exp(5.1) / (np.exp(5.1) + 4)
    assert policy.pop("b2") == pytest.approx(win)
    assert policy.values() == pytest.approx([1 / (np.exp(5.1) + 4)] * 4)


def test_the_mixed_value_of_the_illegal_actions_joins_the_normalization() -> None:
    # 모든 판의 가치가 -1/2 면 나머지 4 수의 Q 는 1/2, b2 는 1 이다. 합법수가 아닌 4 행동은
    # 방문하지 않은 수로 mixed value (-1/2 + 5 x (1/5 x 1 + 4/5 x 1/2)) / 6 = 5/12 를 받아 최솟값이
    # 된다. 그래서 나머지 4 수의 정규화한 Q 는 (1/2 - 5/12) / (1 - 5/12) = 1/7 이다.
    policy = win_in_one_policy(-0.5)
    rest = np.exp(5.1 / 7)
    assert policy.pop("b2") == pytest.approx(np.exp(5.1) / (np.exp(5.1) + 4 * rest))
    assert policy.values() == pytest.approx([rest / (np.exp(5.1) + 4 * rest)] * 4)


# --- 고르는 수 ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("puzzle", "simulations"),
    [
        (TICTACTOE_WIN_IN_ONE, 50),
        (TICTACTOE_BLOCK_THE_LOSS, 50),
        (NANO_CAPTURE_OVER_REPETITION, 100),
    ],
    ids=lambda value: getattr(value, "name", str(value)),
)
def test_it_plays_the_winning_move(puzzle: Puzzle, simulations: int) -> None:
    game, position = position_of(puzzle)
    result = search_for(game, simulations).search(position)
    assert game.render_move(result.chosen) == puzzle.answer
    # 자가 대국과 평가는 temperature 와 상관없이 탐색이 고른 수를 둔다.
    assert result.select_move(1.0, random.Random(0)) is result.chosen


# 이기는 수가 하나뿐인 판은 뺀다. Sequential Halving 은 지는 수에도 방문을 나눠 방문의 평균이
# 이기는 수의 가치보다 낮다(mctx 의 `summary().value` 와 같다).
@pytest.mark.parametrize("case", range(2))
def test_the_root_value_is_seen_from_the_side_to_move(case: int) -> None:
    game, position, sign = root_value_cases()[case]
    value = search_for(game, 200).search(position).value

    assert -1.0 <= value <= 1.0
    assert value * sign > 0.5


def test_the_root_value_is_defined_as_in_puct() -> None:
    """탐색 1번: 루트 평가 v 와 자식의 -v 의 평균이라 0 이다 (`tests.test_mcts` 와 같은 정의)."""
    game = TicTacToe()
    network = ConstantNetwork(game, 0.5)
    result = search_for(game, 1, network=network).search(game.initial_position())

    assert result.value == pytest.approx(0.0)


class FirstMoveWorse(UniformNetwork):
    """균등 정책. 빈 판의 가치는 0.6, 돌이 하나 놓인 판은 -0.2 다."""

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, _ = super().__call__(boards)
        return logits, torch.where(boards.flatten(1).sum(dim=1) == 0, 0.6, -0.2)


def test_the_improved_value_weighs_the_completed_q_by_the_improved_policy() -> None:
    """빈 틱택토(9수)에서 탐색 한 번. 방문한 수의 Q 는 0.2 이고 나머지 8수는 mixed value
    (0.6 + 0.2) / 2 = 0.4 다. sigma 는 0 과 (50 + 1) x 0.1 = 5.1 이라 방문한 수의 확률은
    e^-5.1 / (e^-5.1 + 8) = 0.000761511 이다."""
    game = TicTacToe()
    network = FirstMoveWorse(game.tensor_shape, game.action_space_size)
    result = search_for(game, 1, network=network).search(game.initial_position())

    assert result.improved_value == pytest.approx(0.4 - 0.2 * 0.000761511, abs=1e-7)


def test_the_improved_value_is_not_pulled_down_by_the_losing_moves() -> None:
    """이기는 수가 하나뿐인 판. 방문을 나눈 루트 Q 보다 이기는 수의 가치 1 에 가깝다."""
    game, position = position_of(TICTACTOE_WIN_IN_ONE)
    result = search_for(game, 50).search(position)

    assert result.improved_value is not None
    assert result.value < 0.8
    assert result.improved_value > 0.95


def test_the_chosen_move_is_among_the_most_visited() -> None:
    game = TicTacToe()
    for seed in range(5):
        result = search_for(game, 30, GUMBEL, seed=seed).search(game.initial_position())
        chosen = result.moves.index(result.chosen)
        assert result.visits[chosen] == max(result.visits)


# --- 정책 타깃 ---------------------------------------------------------------------------------


def test_the_policy_target_is_in_the_canonical_frame() -> None:
    game, position = second_to_move()
    assert position.player is Player.SECOND
    for move in game.legal_moves(position)[:3]:
        favourite = game.to_canonical_action_index(position, game.action_index(move))
        result = search_for(game, 30, network=FavouringNetwork(game, favourite)).search(position)

        assert result.policy.shape == (game.action_space_size,)
        assert result.policy.sum() == pytest.approx(1.0)
        assert not result.policy[~game.legal_action_mask(game.canonical(position))].any()
        assert int(np.argmax(result.policy)) == favourite
        assert result.chosen == move


def test_it_never_builds_the_canonical_position(monkeypatch: pytest.MonkeyPatch) -> None:
    game, position = second_to_move()

    def refuse(_: object) -> object:
        raise AssertionError("canonical 을 불렀다")

    monkeypatch.setattr(game, "canonical", refuse)
    search_for(game, 50, GUMBEL, seed=0).search(position)


# --- 시드 --------------------------------------------------------------------------------------


def root_of(config: GumbelConfig, seed: int):
    game = TicTacToe()
    result = search_for(game, 20, config, seed=seed).search(game.initial_position())
    return result.visits, result.chosen, result.policy.tobytes()


def test_the_same_seed_gives_the_same_search() -> None:
    assert root_of(GUMBEL, 3) == root_of(GUMBEL, 3)
    assert len({root_of(GUMBEL, seed) for seed in range(10)}) > 1


def test_without_gumbel_noise_the_seed_changes_nothing() -> None:
    assert len({root_of(QUIET, seed) for seed in range(10)}) == 1


# --- 거절 --------------------------------------------------------------------------------------


def test_it_refuses_a_finished_position() -> None:
    game = TicTacToe()
    finished = game.parse("""
     a   b   c
 3   .   .   .
 2   ▽   ▽   .
 1   ▲   ▲   ▲
차례: ▽   ply: 5
""")
    with pytest.raises(ValueError):
        search_for(game, 10).search(finished)


def test_it_refuses_to_search_without_simulations() -> None:
    with pytest.raises(ValueError):
        search_for(TicTacToe(), 0)


@pytest.mark.parametrize(
    "changes",
    [{"considered": 0}, {"c_visit": -1.0}, {"c_scale": 0.0}, {"gumbel_scale": -1.0}],
    ids=lambda changes: next(iter(changes)),
)
def test_out_of_range_gumbel_values_are_refused(changes: dict) -> None:
    with pytest.raises(ValueError):
        replace(GUMBEL, **changes)


# --- 설정 --------------------------------------------------------------------------------------


def test_gumbel_self_play_takes_no_root_noise_or_temperature() -> None:
    assert SelfPlayConfig(simulations=8, gumbel=GUMBEL).method == "gumbel"
    with pytest.raises(ValueError, match="노이즈"):
        SelfPlayConfig(simulations=8, gumbel=GUMBEL, root_noise=RootNoise(alpha=1.0))
    with pytest.raises(ValueError, match="temperature"):
        SelfPlayConfig(simulations=8, gumbel=GUMBEL, exploration_moves=2)


def test_puct_self_play_keeps_its_root_noise() -> None:
    assert SelfPlayConfig(8, RootNoise(alpha=1.0), 2).method == "puct"
    with pytest.raises(ValueError, match="노이즈"):
        SelfPlayConfig(simulations=8)


# --- 자가 대국 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gumbel_self_play_plays_the_chosen_move_and_keeps_the_improved_policy(seed: int) -> None:
    game = Gungi(NANO_GUNGI)
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    config = SelfPlayConfig(12, gumbel=GUMBEL)
    played = play_self_play_episode(game, network, config, seed=seed)

    # 같은 시드의 탐색 하나로 대국을 따라가면 수마다 같은 노이즈를 뽑는다.
    search = GumbelSearch(game, network, simulations=12, config=GUMBEL, seed=seed)
    position = game.initial_position()
    for move, sample in zip(played.episode.moves, played.samples, strict=True):
        result = search.search(position)
        assert move == result.chosen
        np.testing.assert_array_equal(dense_policy(game, sample), result.policy)
        position = game.apply_move(position, move)


def test_gumbel_self_play_explores_with_the_seed() -> None:
    game = TicTacToe()
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    config = SelfPlayConfig(12, gumbel=GUMBEL)
    games = {
        play_self_play_episode(game, network, config, seed=seed).episode.moves for seed in range(8)
    }
    assert len(games) > 1


# --- 평가와 설정 묶음 --------------------------------------------------------------------------


def test_the_evaluation_gumbel_search_is_quiet_and_the_default_is_puct() -> None:
    game = TicTacToe()
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    assert isinstance(evaluation_search(game, network, simulations=4), MCTS)
    gumbel = evaluation_search(game, network, simulations=20, method="gumbel")
    chosen = {gumbel.search(game.initial_position()).chosen for _ in range(5)}
    assert len(chosen) == 1
    with pytest.raises(ValueError):
        evaluation_search(game, network, simulations=4, method="alphabeta")


def test_choosing_gumbel_keeps_the_simulations_and_drops_the_puct_values() -> None:
    nano = SETUPS["nano-gungi"]
    changed = with_method(nano, "gumbel")
    assert changed.training.self_play == SelfPlayConfig(
        nano.training.self_play.simulations, gumbel=GUMBEL
    )
    assert replace(changed.training, self_play=nano.training.self_play) == nano.training
    assert with_method(nano, "puct") is nano
    with pytest.raises(ValueError):
        with_method(nano, "alphabeta")
    # Gumbel 에는 덮어쓸 루트 노이즈가 없다.
    with pytest.raises(ValueError):
        apply_overrides(changed, {"dirichlet_alpha": 1.0})
    with pytest.raises(ValueError):
        apply_overrides(changed, {"exploration_moves": 2})


def test_the_mini_self_play_uses_its_own_c_scale() -> None:
    # 평가는 게임과 상관없이 `EVALUATION_GUMBEL` 이다 (`evaluation_search`).
    gumbel = with_method(SETUPS["mini-gungi"], "gumbel").training.self_play.gumbel
    assert gumbel == replace(GUMBEL, c_scale=MINI_GUNGI_GUMBEL_C_SCALE)
    assert GUMBEL.c_scale != MINI_GUNGI_GUMBEL_C_SCALE
    assert with_method(SETUPS["nano-gungi"], "gumbel").training.self_play.gumbel == GUMBEL
