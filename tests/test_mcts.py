"""MCTS. 어떤 국면에서 무슨 수를 골랐는지와 낸 방문 분포만 본다."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
import torch

from ai.mcts import MCTS, MCTSAI, RootNoise, RunnerUpAI, SearchResult
from games.base import Game, Player
from games.mini_gungi import Gungi
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe
from tests.stub_networks import UniformNetwork


@dataclass(frozen=True)
class Puzzle:
    """사람 검토를 받은 시험 국면 (`.scratch/alphazero-verification/spec.md`)."""

    name: str
    game: Callable[[], Game]
    board: str
    # `board` 에서 읽은 국면에 이어 두면 시험 국면이 된다.
    played: str
    legal_moves: int
    answer: str
    simulations: int


TICTACTOE_WIN_IN_ONE = Puzzle(
    name="tictactoe-win-in-one",
    game=TicTacToe,
    board="""
     a   b   c
 3   .   ▽   ▲
 2   .   .   .
 1   ▲   ▽   .
차례: ▲   ply: 4
""",
    played="",
    legal_moves=5,
    answer="b2",
    simulations=50,
)

TICTACTOE_BLOCK_THE_LOSS = Puzzle(
    name="tictactoe-block-the-loss",
    game=TicTacToe,
    board="""
     a   b   c
 3   ▲   ▽   ▲
 2   ▲   .   ▽
 1   .   .   .
차례: ▽   ply: 5
""",
    played="",
    legal_moves=4,
    answer="a1",
    simulations=50,
)

# 시험 국면은 판의 두 번째 출현이다. `b4-c4` 를 두면 세 번째가 되어 반복 무승부다.
NANO_TAKE_THE_REPETITION = Puzzle(
    name="nano-take-the-repetition",
    game=lambda: Gungi(NANO_GUNGI),
    board="""
     a       b       c
 4   .       .      ▽帥
 3 ▲大/▽兵  ▽大      .
 2   .       .      ▲兵
 1  ▲帥      .       .
차례: ▲   ply: 4
""",
    played="a1-a2 c4-b4 a2-a1 b4-c4 a1-a2 c4-b4 a2-a1",
    legal_moves=11,
    answer="b4-c4",
    # 지는 수 하나에는 상대의 응수가 14개까지 있고, 帥 를 잡는 응수는 균등 정책에서 뒤쪽 순번이다.
    # 100회에서는 정답이 다른 6수와 최다 방문 동률이다. 114회부터 정답이 홀로 앞선다.
    simulations=400,
)

# `a3-a2` 는 帥 잡기, `a3-a4` 는 반복 무승부다.
NANO_CAPTURE_OVER_REPETITION = Puzzle(
    name="nano-capture-over-repetition",
    game=lambda: Gungi(NANO_GUNGI),
    board="""
     a       b       c
 4  ▽兵     ▽帥     ▽大
 3   .       .       .
 2  ▲帥      .      ▲兵
 1  ▲大      .       .
차례: ▲   ply: 2
""",
    played="a1-b1 a4-a3 b1-a1 a3-a4 a1-b1 a4-a3 b1-a1",
    legal_moves=9,
    answer="a3-a2",
    simulations=100,
)

PUZZLES = (
    TICTACTOE_WIN_IN_ONE,
    TICTACTOE_BLOCK_THE_LOSS,
    NANO_TAKE_THE_REPETITION,
    NANO_CAPTURE_OVER_REPETITION,
)


def position_of(puzzle: Puzzle) -> tuple[Game, Any]:
    game = puzzle.game()
    position = game.parse(puzzle.board)
    for text in puzzle.played.split():
        position = game.apply_move(position, game.parse_move(text))
    return game, position


def mcts_for(game: Game, simulations: int, mcts_class: type[MCTS] = MCTS) -> MCTS:
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    return mcts_class(game, network, simulations=simulations)


@pytest.mark.parametrize("puzzle", PUZZLES, ids=lambda p: p.name)
def test_it_picks_the_right_move(puzzle: Puzzle) -> None:
    game, position = position_of(puzzle)
    assert len(game.legal_moves(position)) == puzzle.legal_moves
    ai = MCTSAI(mcts_for(game, puzzle.simulations), seed=0)
    assert game.render_move(ai.choose(position)) == puzzle.answer


class FlippedBackupMCTS(MCTS):
    """백업 부호가 뒤집힌 탐색."""

    def _backup(self, path, value: float) -> None:
        super()._backup(path, -value)


@pytest.mark.parametrize("puzzle", PUZZLES, ids=lambda p: p.name)
def test_a_flipped_backup_sign_fails_the_puzzle(puzzle: Puzzle) -> None:
    """뒤집어도 맞히는 시험은 부호를 시험하지 못한다."""
    game, position = position_of(puzzle)
    ai = MCTSAI(mcts_for(game, puzzle.simulations, FlippedBackupMCTS), seed=0)
    assert game.render_move(ai.choose(position)) != puzzle.answer


def second_to_move() -> tuple[Game, Any]:
    """후수 차례의 군의. 원래 프레임과 정규형 프레임의 행동 인덱스가 다르다."""
    return position_of(NANO_TAKE_THE_REPETITION)


def test_the_visit_distribution_is_in_the_canonical_frame() -> None:
    game, position = second_to_move()
    assert position.player is Player.SECOND
    result = mcts_for(game, simulations=100).search(position)

    assert result.moves == game.legal_moves(position)
    assert sum(result.visits) == 100
    assert result.policy.shape == (game.action_space_size,)
    assert result.policy.sum() == pytest.approx(1.0)
    for move, visits in zip(result.moves, result.visits, strict=True):
        index = game.to_canonical_action_index(position, game.action_index(move))
        assert result.policy[index] == pytest.approx(visits / 100)
    # 원래 프레임의 인덱스로 담았다면 이 마스크 밖에 질량이 남는다.
    assert not result.policy[~game.legal_action_mask(game.canonical(position))].any()


# 둘 차례인 쪽(후수)이 이기는 판과 지는 판. 루트 Q 의 부호를 본다.
TICTACTOE_SECOND_WINS = """
     a   b   c
 3   ▲   ▲   .
 2   ▽   ▽   .
 1   ▲   .   .
차례: ▽   ply: 5
"""
# ▲ 가 b3 와 a2 를 함께 노린다. ▽ 는 하나만 막는다.
TICTACTOE_SECOND_LOSES = """
     a   b   c
 3   ▲   .   ▲
 2   .   ▽   .
 1   ▲   .   ▽
차례: ▽   ply: 5
"""


# 선수가 어느 수를 두어도 이긴다(c3·a1 은 바로, c1 은 한 수 뒤에).
TICTACTOE_FIRST_WINS_ANYWAY = """
     a   b   c
 3   ▲   ▲   .
 2   ▲   ▽   ▽
 1   .   ▽   .
차례: ▲   ply: 6
"""


def root_value_cases() -> list[tuple[Any, Any, float]]:
    """(게임, 국면, 루트 Q 의 부호). 선수 차례·후수 차례가 다 있다. 앞의 둘은 어느 수를 두어도
    결과가 같은 판이고, 뒤의 둘은 이기는 수가 하나뿐인 판이다."""
    game, first_wins = position_of(TICTACTOE_WIN_IN_ONE)
    return [
        (game, game.parse(TICTACTOE_FIRST_WINS_ANYWAY), 1.0),
        (game, game.parse(TICTACTOE_SECOND_LOSES), -1.0),
        (game, first_wins, 1.0),
        (game, game.parse(TICTACTOE_SECOND_WINS), 1.0),
    ]


@pytest.mark.parametrize("case", range(4))
def test_the_root_value_is_seen_from_the_side_to_move(case: int) -> None:
    game, position, sign = root_value_cases()[case]
    value = mcts_for(game, simulations=200).search(position).value

    assert -1.0 <= value <= 1.0
    assert value * sign > 0.5


def test_the_root_value_averages_the_root_evaluation_and_the_simulations() -> None:
    """탐색 1번: 루트 평가 v 와, 자식 평가 v 를 둔 쪽 시점으로 바꾼 -v 의 평균이라 0 이다.
    루트 평가를 빼면 -v, 부호를 거꾸로 하면 v 다."""
    game = TicTacToe()
    network = ConstantValueNetwork(game, 0.5)
    result = MCTS(game, network, simulations=1).search(game.initial_position())

    assert result.value == pytest.approx(0.0)


class ConstantValueNetwork(UniformNetwork):
    """균등 정책, 모든 판의 가치가 `value` 다."""

    def __init__(self, game: Game, value: float) -> None:
        super().__init__(game.tensor_shape, game.action_space_size)
        self._value = value

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = super().__call__(boards)
        return logits, values + self._value


class FavouringNetwork(UniformNetwork):
    """정규형 행동 인덱스 하나만 크게 선호한다."""

    def __init__(self, game: Game, favourite: int) -> None:
        super().__init__(game.tensor_shape, game.action_space_size)
        self._favourite = favourite

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = super().__call__(boards)
        logits[:, self._favourite] = 20.0
        return logits, values


def test_the_policy_is_read_in_the_canonical_frame() -> None:
    game, position = second_to_move()
    for move in game.legal_moves(position):
        favourite = game.to_canonical_action_index(position, game.action_index(move))
        search = MCTS(game, FavouringNetwork(game, favourite), simulations=1)
        assert MCTSAI(search).choose(position) == move, game.render_move(move)


def test_it_never_builds_the_canonical_position(monkeypatch: pytest.MonkeyPatch) -> None:
    game, position = second_to_move()

    def refuse(_: object) -> object:
        raise AssertionError("canonical 을 불렀다")

    monkeypatch.setattr(game, "canonical", refuse)
    mcts_for(game, simulations=100).search(position)


def test_finished_positions_are_judged_by_the_rules_not_the_network() -> None:
    game = TicTacToe()
    # 빈 칸이 하나라 모든 수순이 한 수 만에 끝난다. 평가할 것은 루트뿐이다.
    position = game.parse("""
     a   b   c
 3   ▲   ▽   ▲
 2   ▲   ▽   ▽
 1   ▽   ▲   .
차례: ▲   ply: 8
""")
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    result = MCTS(game, network, simulations=20).search(position)
    assert result.visits == (20,)
    assert network.calls == 1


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
        mcts_for(game, simulations=10).search(finished)


def test_it_refuses_a_canonical_position() -> None:
    game, position = second_to_move()
    with pytest.raises(ValueError):
        mcts_for(game, simulations=10).search(game.canonical(position))


def test_it_refuses_to_search_without_simulations() -> None:
    with pytest.raises(ValueError):
        mcts_for(TicTacToe(), simulations=0)


# 중간 결과를 내는 탐색 (대국 화면의 추천수).


def test_the_progress_reports_every_so_many_simulations() -> None:
    game, position = second_to_move()
    snapshots = list(mcts_for(game, simulations=50).search_progress(position, every=20))

    # 20·40번째와 마지막(50번째). 트리 하나를 키우므로 방문 수가 쌓인다.
    assert [sum(snapshot.visits) for snapshot in snapshots] == [20, 40, 50]
    for earlier, later in pairwise(snapshots):
        assert all(a <= b for a, b in zip(earlier.visits, later.visits, strict=True))


@pytest.mark.parametrize("noise", [None, RootNoise(alpha=0.3)])
def test_the_last_progress_is_the_result_of_the_search(noise: RootNoise | None) -> None:
    game, position = second_to_move()
    network = UniformNetwork(game.tensor_shape, game.action_space_size)

    def search() -> MCTS:
        return MCTS(game, network, simulations=60, root_noise=noise, seed=3)

    *_, last = search().search_progress(position, every=7)
    whole = search().search(position)

    assert last.moves == whole.moves
    assert last.visits == whole.visits
    assert np.array_equal(last.policy, whole.policy)
    assert last.value == whole.value


def test_the_progress_needs_a_positive_interval() -> None:
    game = TicTacToe()
    with pytest.raises(ValueError):
        next(mcts_for(game, simulations=10).search_progress(game.initial_position(), every=0))


def test_the_progress_refuses_a_finished_position() -> None:
    game = TicTacToe()
    position = game.parse("""
     a   b   c
 3   ▲   ▲   ▲
 2   ▽   ▽   .
 1   .   .   .
차례: ▽   ply: 5
""")
    with pytest.raises(ValueError):
        next(mcts_for(game, simulations=10).search_progress(position, every=5))


def noisy_search(seed: int, noise: RootNoise | None) -> SearchResult:
    game = TicTacToe()
    network = UniformNetwork(game.tensor_shape, game.action_space_size)
    search = MCTS(game, network, simulations=50, root_noise=noise, seed=seed)
    return search.search(game.initial_position())


def test_root_noise_changes_the_visits_with_the_seed() -> None:
    noise = RootNoise(alpha=1.8)
    visits = {noisy_search(seed, noise).visits for seed in range(10)}
    assert len(visits) > 1
    assert noisy_search(3, noise).visits == noisy_search(3, noise).visits


def test_without_root_noise_the_seed_changes_nothing() -> None:
    assert len({noisy_search(seed, noise=None).visits for seed in range(10)}) == 1


def result_with_visits(*visits: int) -> SearchResult:
    game = TicTacToe()
    moves = game.legal_moves(game.initial_position())[: len(visits)]
    return SearchResult(
        moves, visits, np.zeros(game.action_space_size, dtype=np.float32), value=0.0
    )


def chosen_counts(result: SearchResult, temperature: float, draws: int = 4000) -> list[int]:
    rng = random.Random(0)
    chosen = [result.select_move(temperature, rng) for _ in range(draws)]
    return [chosen.count(move) for move in result.moves]


def test_temperature_zero_picks_among_the_most_visited_moves() -> None:
    counts = chosen_counts(result_with_visits(5, 20, 20, 0), temperature=0)
    assert counts[0] == counts[3] == 0
    assert counts[1] > 1500 and counts[2] > 1500


def test_temperature_one_picks_in_proportion_to_the_visits() -> None:
    counts = chosen_counts(result_with_visits(10, 30, 0), temperature=1)
    assert 800 <= counts[0] <= 1200
    assert counts[2] == 0


def test_a_low_temperature_sharpens_without_overflowing() -> None:
    counts = chosen_counts(result_with_visits(400, 800), temperature=0.001)
    assert counts == [0, 4000]


def test_a_negative_temperature_is_refused() -> None:
    with pytest.raises(ValueError):
        result_with_visits(1, 2).select_move(-1.0, random.Random(0))


def runner_up_counts(
    result: SearchResult, probability: float, *, min_share: float = 0.1, draws: int = 4000
) -> list[int]:
    ai = RunnerUpAI(lambda position: result, probability, min_share=min_share, seed=0)
    chosen = [ai.choose(None) for _ in range(draws)]
    return [chosen.count(move) for move in result.moves]


def test_without_the_probability_the_runner_up_ai_plays_the_most_visited_move() -> None:
    assert runner_up_counts(result_with_visits(10, 50, 30), 0.0) == [0, 4000, 0]


def test_it_plays_the_second_and_third_moves_in_proportion_to_their_visits() -> None:
    # 1위 50, 2위 30, 3위 15, 4위 5. 4위는 두지 않는다.
    counts = runner_up_counts(result_with_visits(15, 50, 5, 30), 1.0)

    assert counts[1] == counts[2] == 0
    assert 1250 <= counts[0] <= 1450
    assert 2550 <= counts[3] <= 2750


def test_the_probability_sets_how_often_the_best_move_is_missed() -> None:
    counts = runner_up_counts(result_with_visits(50, 50 - 1, 1), 0.25)

    assert 900 <= counts[1] <= 1100
    assert counts[0] + counts[1] == 4000


def test_a_move_visited_too_rarely_is_never_played_instead() -> None:
    # 2위의 방문 비율은 5% 다.
    assert runner_up_counts(result_with_visits(95, 5), 1.0) == [4000, 0]
    assert runner_up_counts(result_with_visits(95, 5), 1.0, min_share=0.05) == [0, 4000]


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_a_runner_up_probability_outside_zero_to_one_is_refused(probability: float) -> None:
    with pytest.raises(ValueError):
        RunnerUpAI(lambda position: result_with_visits(1), probability)
