"""자가 대국. 돌려준 `Episode` 와 학습 샘플만 본다."""

from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import cache
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
import torch

from ai.mcts import RootNoise
from ai.self_play import (
    SampleExtras,
    SelfPlayConfig,
    SelfPlayResult,
    TrainingSample,
    play_self_play_episode,
)
from games.base import Game, Outcome, Player
from games.mini_gungi import EndReason, Gungi, PieceType, Placement
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import GUMBEL, NANO_GUNGI_SELF_PLAY, TICTACTOE_SELF_PLAY
from tests.samples import dense_policy, legal_mask
from tests.stub_networks import UniformNetwork

# 탐색 횟수만 줄여 빠르게 돈다.
TICTACTOE = replace(TICTACTOE_SELF_PLAY, simulations=16)
NANO = replace(NANO_GUNGI_SELF_PLAY, simulations=16)


def play(game: Game, config: SelfPlayConfig, seed: int) -> SelfPlayResult:
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    return play_self_play_episode(game, network, config, seed=seed)


@cache
def nano_results() -> tuple[tuple[Gungi, SelfPlayResult], ...]:
    """시드 0~29 의 나노 자가 대국. 여러 테스트가 같은 대국을 읽는다."""
    game = Gungi(NANO_GUNGI)
    return tuple((game, play(game, NANO, seed)) for seed in range(30))


def steps_of(game: Game, result: SelfPlayResult) -> Iterator[tuple[Any, Any, TrainingSample]]:
    """대국을 다시 두며 수를 둔 국면, 그 수, 그 학습 샘플을 낸다."""
    position = game.initial_position()
    for move, sample in zip(result.episode.moves, result.samples, strict=True):
        yield position, move, sample
        position = game.apply_move(position, move)
    assert position == result.episode.final_position


def canonical_index(game: Game, position: Any, move: Any) -> int:
    return game.to_canonical_action_index(position, game.action_index(move))


def test_every_move_leaves_a_sample_of_the_position_it_was_played_from() -> None:
    for game, result in nano_results():
        assert game.outcome(result.episode.final_position) is result.episode.outcome
        # 한 수에 학습 샘플 하나다. 거울 증강은 없다 (ADR-0005).
        for position, _, sample in steps_of(game, result):
            canonical = game.canonical(position)
            assert sample.board.dtype == np.float32
            np.testing.assert_array_equal(sample.board, game.encode(canonical))
            # 합법수의 자리만, 인덱스가 커지는 순서로 담는다.
            legal = np.flatnonzero(game.legal_action_mask(canonical))
            np.testing.assert_array_equal(sample.policy.indices, legal)
            assert sample.policy.indices.dtype == np.int32
            assert sample.policy.probabilities.dtype == np.float32
            assert sample.policy.probabilities.sum() == pytest.approx(1.0)


def test_the_policy_is_in_the_canonical_frame() -> None:
    would_catch_the_original_frame = 0
    for game, result in nano_results():
        for position, _, sample in steps_of(game, result):
            if position.player is Player.FIRST:
                continue
            policy, mask = dense_policy(game, sample), legal_mask(game, sample)
            np.testing.assert_array_equal(mask, game.legal_action_mask(game.canonical(position)))
            # 같은 분포를 원래 프레임의 인덱스로 담았다면 위의 검사에 걸리는 국면인지 본다.
            visited = [
                game.action_index(move)
                for move in game.legal_moves(position)
                if policy[canonical_index(game, position, move)] > 0
            ]
            would_catch_the_original_frame += not mask[visited].all()
    assert would_catch_the_original_frame > 0


def check_value_targets(game: Game, result: SelfPlayResult) -> None:
    winner = result.episode.outcome.winner
    for position, _, sample in steps_of(game, result):
        if winner is None:
            assert sample.value == 0.0
        else:
            assert sample.value == (1.0 if position.player is winner else -1.0)


@pytest.mark.parametrize("outcome", Outcome, ids=lambda o: o.name)
def test_the_value_target_is_the_result_seen_by_the_side_to_move(outcome: Outcome) -> None:
    game = TicTacToe()
    results = (play(game, TICTACTOE, seed) for seed in range(100))
    result = next(r for r in results if r.episode.outcome is outcome)

    if outcome is Outcome.FIRST_WINS:
        assert [s.value for s in result.samples[:2]] == [1.0, -1.0]
    check_value_targets(game, result)


@pytest.mark.parametrize(
    ("move_limit", "simulations", "reason"),
    [
        # 탐색이 얕으면 반복에 이르기 전에 帥 가 잡힌다.
        (NANO_GUNGI.move_limit, 50, EndReason.REPETITION),
        (2, NANO.simulations, EndReason.MOVE_LIMIT),
    ],
    ids=["repetition", "move-limit"],
)
def test_draws_by_the_path_give_zero_targets(
    move_limit: int, simulations: int, reason: EndReason
) -> None:
    game = Gungi(replace(NANO_GUNGI, move_limit=move_limit))
    config = replace(NANO, simulations=simulations)
    results = (play(game, config, seed) for seed in range(100))
    result = next(r for r in results if game.end_reason(r.episode.final_position) is reason)

    assert result.samples
    check_value_targets(game, result)


def played_a_most_visited_move(exploration: bool) -> list[bool]:
    """탐색 구간 안(또는 밖)의 수마다, 가장 많이 방문한 수를 두었는지."""
    answers = []
    for game, result in nano_results():
        for number, (position, move, sample) in enumerate(steps_of(game, result)):
            if (number < NANO.exploration_moves) is exploration:
                chosen = dense_policy(game, sample)[canonical_index(game, position, move)]
                answers.append(bool(chosen == sample.policy.probabilities.max()))
    return answers


def test_the_first_moves_are_drawn_in_proportion_to_the_visits() -> None:
    assert not all(played_a_most_visited_move(exploration=True))


def test_the_later_moves_are_the_most_visited_ones() -> None:
    answers = played_a_most_visited_move(exploration=False)
    assert answers
    assert all(answers)


def test_the_exploration_ends_after_the_configured_number_of_moves() -> None:
    """마지막 탐색 수까지 비례로 고른다. 하나라도 일찍 끊으면 그 수는 늘 최다 방문이다."""
    last = NANO.exploration_moves - 1
    off_the_top = 0
    for game, result in nano_results():
        steps = list(steps_of(game, result))
        if len(steps) > last:
            position, move, sample = steps[last]
            chosen = dense_policy(game, sample)[canonical_index(game, position, move)]
            off_the_top += bool(chosen < sample.policy.probabilities.max())
    assert off_the_top > 0


def first_policies(config: SelfPlayConfig) -> list[bytes]:
    """시드 0~9 의 첫 방문 분포."""
    game = TicTacToe()
    samples = [play(game, config, seed).samples[0] for seed in range(10)]
    return [sample.policy.probabilities.tobytes() for sample in samples]


def with_noise(alpha: float = 1.8, epsilon: float = 0.25) -> SelfPlayConfig:
    return replace(TICTACTOE, root_noise=RootNoise(alpha, epsilon))


def test_the_search_uses_root_noise() -> None:
    # 균등 신경망의 탐색은 노이즈가 없으면 시드와 무관하다.
    assert len(set(first_policies(TICTACTOE))) > 1
    assert len(set(first_policies(with_noise(epsilon=0.0)))) == 1


def all_policies(config: SelfPlayConfig) -> list[bytes]:
    """시드 0~9 의 대국에 나온 모든 방문 분포."""
    game = TicTacToe()
    samples = [s for seed in range(10) for s in play(game, config, seed).samples]
    return [sample.policy.probabilities.tobytes() for sample in samples]


@pytest.mark.parametrize(
    "changed",
    [with_noise(alpha=0.03), replace(TICTACTOE, c_puct=0.01)],
    ids=["dirichlet-alpha", "c-puct"],
)
def test_the_search_takes_its_settings_from_the_config(changed: SelfPlayConfig) -> None:
    # c_puct 는 0 이 아닌 가치(끝난 국면)에 닿아야 분포를 바꾼다. 그래서 대국 전체를 본다.
    assert all_policies(changed) != all_policies(TICTACTOE)


def test_the_same_seed_gives_the_same_episode_and_samples() -> None:
    game = Gungi(NANO_GUNGI)
    first, second = play(game, NANO, seed=7), play(game, NANO, seed=7)

    assert first.episode == second.episode
    for one, other in zip(first.samples, second.samples, strict=True):
        np.testing.assert_array_equal(one.board, other.board)
        np.testing.assert_array_equal(one.policy.indices, other.policy.indices)
        np.testing.assert_array_equal(one.policy.probabilities, other.policy.probabilities)
        assert one.value == other.value


def test_an_episode_can_start_from_a_given_position() -> None:
    """주어진 국면에서 두기 시작하고, temperature 1 인 수는 그 대국에서 둔 수로 센다."""
    game = Gungi(NANO_GUNGI)
    start = game.initial_position()
    for text in ("b1-a1", "a3-b3"):
        start = game.apply_move(start, game.parse_move(text))
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    last = NANO.exploration_moves - 1
    off_the_top = 0

    for seed in range(20):
        result = play_self_play_episode(game, network, NANO, seed=seed, start=start)

        winner = result.episode.outcome.winner
        position = start
        steps = zip(result.episode.moves, result.samples, strict=True)
        for number, (move, sample) in enumerate(steps):
            np.testing.assert_array_equal(sample.board, game.encode(position))
            expected = 0.0 if winner is None else (1.0 if position.player is winner else -1.0)
            assert sample.value == expected
            if number == last:
                chosen = dense_policy(game, sample)[canonical_index(game, position, move)]
                off_the_top += bool(chosen < sample.policy.probabilities.max())
            position = game.apply_move(position, move)
        assert position == result.episode.final_position

    # `ply` 2 에서 시작해도 첫 수들은 방문 수에 비례해 고른다.
    assert off_the_top > 0


# --- 학습 방법이 더하는 정보 (M2~M5) -------------------------------------------------------------


class ScriptedNetwork:
    """`ply` 마다 정한 가치와 가장 좋은 정규형 행동을 낸다. 군의 텐서의 마지막 평면이 진행도다."""

    def __init__(self, game: Gungi, move_limit: int, script: Sequence[tuple[float, int | None]]):
        self._actions = game.action_space_size
        self._move_limit = move_limit
        self._script = script

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = torch.zeros(len(boards), self._actions)
        values = torch.zeros(len(boards))
        for row, board in enumerate(boards):
            value, favoured = self._script[round(board[-1, 0, 0].item() * self._move_limit)]
            values[row] = value
            if favoured is not None:
                logits[row, favoured] = 50.0
        return logits, values


# 신경망이 한 수를 거의 확신하면 개선된 정책도 그 수에 몰린다. 탐색 한 번이면 탐색 가치는 그 수의
# Q, 곧 다음 국면의 가치의 부호를 바꾼 것이라 손으로 계산할 수 있다.
ONE_SIMULATION = SelfPlayConfig(1, gumbel=GUMBEL)
# λ 는 1 - 1/2 = 0.5 와 0 이다. 둘째는 지금 국면의 탐색 가치 그대로다.
ALL_EXTRAS = SampleExtras(
    opponent_policy=True, short_value_horizons=(2.0, 1.0), search_value=True, surprise=True
)


def three_moves() -> tuple[Gungi, ScriptedNetwork]:
    """세 수 만에 무승부로 끝나는 나노와, 늘 첫 합법수를 두게 하는 신경망."""
    game = Gungi(replace(NANO_GUNGI, move_limit=3))
    script: list[tuple[float, int | None]] = []
    position = game.initial_position()
    for value in (0.6, -0.2, 0.4):
        move = game.legal_moves(position)[0]
        script.append((value, canonical_index(game, position, move)))
        position = game.apply_move(position, move)
    return game, ScriptedNetwork(game, 3, script)


def drawn_in_three() -> SelfPlayResult:
    game, network = three_moves()
    result = play_self_play_episode(game, network, ONE_SIMULATION, seed=0, extras=ALL_EXTRAS)
    assert len(result.samples) == 3
    assert result.episode.outcome is Outcome.DRAW
    return result


# 2x2 판에 帥 만 하나씩 있다. 선수가 a1 → b1 로 비켜도 후수가 b2 → b1 로 잡는다.
MARSHALS = replace(
    NANO_GUNGI, width=2, height=2, setup=(Placement(PieceType.MARSHAL, 0, 0),), move_limit=10
)


def lost_in_two() -> tuple[Gungi, SelfPlayResult]:
    game = Gungi(MARSHALS)

    def index(text: str) -> int:
        return game.action_index(game.parse_move(text))

    # 후수의 b2-b1 은 정규형(180° 회전)에서 a1-a2 다.
    script = [(0.2, index("a1-b1")), (0.5, index("a1-a2"))]
    network = ScriptedNetwork(game, 10, script)
    result = play_self_play_episode(game, network, ONE_SIMULATION, seed=0, extras=ALL_EXTRAS)
    assert [game.render_move(move) for move in result.episode.moves] == ["a1-b1", "b2-b1"]
    assert result.episode.outcome is Outcome.SECOND_WINS
    return game, result


def test_the_search_value_is_kept_for_the_side_to_move() -> None:
    # 다음 국면의 -0.2, 0.4 의 부호를 바꾼 것과 무승부 0
    assert [s.search_value for s in drawn_in_three().samples] == pytest.approx([0.2, -0.4, 0.0])
    # 다음 국면의 0.5 의 부호를 바꾼 것과 이김 1
    _, lost = lost_in_two()
    assert [s.search_value for s in lost.samples] == pytest.approx([-0.5, 1.0])


def test_the_puct_search_value_is_the_root_value() -> None:
    """PUCT 에는 개선된 정책이 없다. 첫 국면의 탐색은 같은 시드의 탐색 하나와 같다."""
    game = Gungi(NANO_GUNGI)
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    extras = SampleExtras(search_value=True)
    first = play_self_play_episode(game, network, NANO, seed=3, extras=extras).samples[0]

    search = NANO.search(game, network, seed=3, device="cpu")
    assert first.search_value == search.search(game.initial_position()).value


def test_the_short_value_averages_the_coming_search_values_and_the_result() -> None:
    # 0.5·0.2 + 0.25·0.4 + 0.125·0 + 0.125·0,  0.5·-0.4 + 0.25·0 + 0.25·0,  0
    drawn = [s.short_values for s in drawn_in_three().samples]
    assert [first for first, _ in drawn] == pytest.approx([0.2, -0.2, 0.0])
    assert [second for _, second in drawn] == pytest.approx([0.2, -0.4, 0.0])
    # 0.5·-0.5 + 0.25·-1 + 0.25·-1,  0.5·1 + 0.5·1
    _, lost = lost_in_two()
    values = [s.short_values for s in lost.samples]
    assert [first for first, _ in values] == pytest.approx([-0.75, 1.0])
    assert [second for _, second in values] == pytest.approx([-0.5, 1.0])


def test_the_opponent_policy_is_seen_from_the_side_to_move() -> None:
    game, result = lost_in_two()
    first, last = result.samples

    # 선수의 눈에는 후수의 수가 원래 좌표 그대로다.
    assert first.opponent_policy is not None
    best = first.opponent_policy.indices[first.opponent_policy.probabilities.argmax()]
    assert best == game.action_index(game.parse_move("b2-b1"))
    # 마지막 국면에는 다음 수가 없다.
    assert last.opponent_policy is None


@pytest.mark.parametrize("player", Player)
def test_the_opponent_policy_holds_the_next_policy_target_of_both_sides(player: Player) -> None:
    game = Gungi(NANO_GUNGI)
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    config = SelfPlayConfig(16, gumbel=GUMBEL)
    checked = 0
    for seed in range(5):
        result = play_self_play_episode(game, network, config, seed=seed, extras=ALL_EXTRAS)
        steps = list(steps_of(game, result))
        for (position, _, sample), (following, _, reply) in pairwise(steps):
            if position.player is not player:
                continue
            checked += 1
            seen = sample.opponent_policy
            assert seen is not None
            assert seen.probabilities.all()
            assert seen.probabilities.sum() == pytest.approx(1.0)
            for index, probability in zip(seen.indices, seen.probabilities, strict=True):
                original = game.from_canonical_action_index(position, int(index))
                move = game.move_from_action_index(original)
                assert move in game.legal_moves(following)
                expected = dense_policy(game, reply)
                assert probability == expected[canonical_index(game, following, move)]
    assert checked


def test_the_surprise_is_the_divergence_of_the_policy_target_from_the_prior() -> None:
    game = Gungi(MARSHALS)
    start = game.initial_position()
    indices = [game.action_index(move) for move in game.legal_moves(start)]
    # 셋의 사전 확률은 1/8, 2/8, 5/8 이다.
    priors = np.array([1, 2, 5]) / 8
    logits = torch.full((game.action_space_size,), 9.0)
    logits[indices] = torch.log(torch.tensor([1.0, 2.0, 5.0]))

    def network(boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return logits.repeat(len(boards), 1), torch.zeros(len(boards))

    config = SelfPlayConfig(4, gumbel=GUMBEL)
    sample = play_self_play_episode(game, network, config, seed=0, extras=ALL_EXTRAS).samples[0]

    target = dense_policy(game, sample)[indices]
    assert sample.surprise == pytest.approx((target * np.log(target / priors)).sum(), abs=1e-6)
    assert sample.surprise is not None and sample.surprise > 0.01


def test_a_search_that_agrees_with_the_prior_is_not_surprising() -> None:
    game = Gungi(replace(NANO_GUNGI, move_limit=1))
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    config = SelfPlayConfig(4, gumbel=GUMBEL)
    [sample] = play_self_play_episode(game, network, config, seed=0, extras=ALL_EXTRAS).samples

    assert sample.surprise == pytest.approx(0.0, abs=1e-9)
    assert sample.surprise is not None and sample.surprise >= 0


def test_a_sample_holds_no_extras_unless_they_are_asked_for() -> None:
    for _, result in nano_results():
        for sample in result.samples:
            extras = (sample.opponent_policy, sample.search_value, sample.surprise)
            assert extras == (None, None, None)
            assert sample.short_values == ()
