"""Rust 로 옮긴 자가 대국이 Python 과 같은 수를 두는지 (ADR-0012).

Python 이 정답지다. 고른 수가 하나라도 다르면 실패이고, 정책 타깃 같은 실수 값만 1e-6 까지 다를 수
있다. Python 에 원래 있던 오류는 이 비교로 찾지 못한다.

컴파일한 모듈이 없으면 로컬에서는 건너뛰고 CI 에서는 실패한다.
"""

import json
import os
import random
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch

from ai.batched import EvaluationCache
from ai.checkpoint import checkpoint_path
from ai.gumbel import GumbelSearch, numpy_sum
from ai.resnet import ResNet, ResNetConfig
from ai.self_play import SampleExtras, SelfPlayConfig, play_self_play_episodes
from ai.training import TrainingConfig
from ai.workers import SelfPlayWorkers
from engine.pieces import PieceType
from engine.position import Position
from games.base import Outcome, Player
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import (
    MINI_GUNGI,
    Gungi,
    GungiDrop,
    GungiMove,
    GungiPosition,
    Placement,
)
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import TicTacToe
from native import self_play as native
from native.rules import RustModuleMissing, cells, path_nodes, rust_rules
from scripts.shared.engines import self_player
from scripts.shared.hyperparameters import GUMBEL, NANO_GUNGI_SELF_PLAY
from scripts.shared.setups import SETUPS
from scripts.train import main
from tests.stub_networks import PerBoardModule
from tests.test_batched import PerBoardNetwork
from tests.test_position_cost import VARIANTS, WITH_HANDS, long_walk, random_walk
from tests.test_train_script import METHODS, small

try:
    import gungi_rust
except ImportError:
    if os.environ.get("CI"):
        raise
    pytest.skip("Rust 모듈을 빌드하지 않았다", allow_module_level=True)

EXTRAS = SampleExtras(
    opponent_policy=True, short_value_horizons=(3.0, 10.0), search_value=True, surprise=True
)
CLOSE = 1e-6


class WavyNetwork:
    """판마다 들쭉날쭉한 출력. 같은 값이 거의 없어 실수 계산의 순서가 드러난다."""

    def __init__(self, action_space_size: int) -> None:
        self._ramp = torch.arange(action_space_size) * 1.7
        self.sizes: list[int] = []

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.sizes.append(len(boards))
        weights = torch.sin(torch.arange(boards[0].numel()) * 0.91)
        mark = (boards.flatten(1) * weights).sum(dim=1)
        return 4 * torch.sin(mark[:, None] * 3.1 + self._ramp), torch.tanh(2 * torch.sin(5 * mark))


NETWORKS = {"per-board": PerBoardNetwork, "wavy": WavyNetwork}


def repeating_walk(game: Gungi, seed: int) -> list[GungiPosition]:
    """앞서 나온 판으로 되도록 돌아가는 대국의 국면 전부. 반복으로 끝난다."""
    rng = random.Random(seed)
    position = game.initial_position()
    reached = [position]
    boards = {game.board_key(position)}
    while moves := game.legal_moves(position):
        children = [game.apply_move(position, move) for move in moves]
        again = [child for child in children if child.engine_position.earlier_occurrences]
        going = [child for child in children if game.outcome(child) is None]
        # 두 수 뒤에 앞선 판으로 돌아갈 수 있는 수를 먼저 고른다.
        returning = [
            child
            for child in going
            if any(
                game.board_key(game.apply_move(child, move)) in boards
                for move in game.legal_moves(child)
            )
        ]
        position = rng.choice(again or returning or going or children)
        reached.append(position)
        boards.add(game.board_key(position))
    return reached


@cache
def walks(variant: str) -> tuple[list[GungiPosition], ...]:
    game = Gungi(WITH_HANDS[variant])
    return (
        *(random_walk(game, seed) for seed in range(6)),
        *(long_walk(game, seed) for seed in range(3)),
        repeating_walk(game, 0),
    )


# 규칙과 신경망 입력


def assert_same_rules(game: Gungi, rules, position: GungiPosition) -> None:
    path = path_nodes(game, position.engine_position)
    earlier, ending, moves = rules.evaluate(path)

    assert earlier == position.engine_position.earlier_occurrences
    if ending is None:
        assert game.outcome(position) is None
    else:
        winner, reason = ending
        assert native.END_REASONS[reason] is game.end_reason(position)
        player = None if winner is None else (Player.FIRST, Player.SECOND)[winner]
        outcome = game.outcome(position)
        assert isinstance(outcome, Outcome)
        assert outcome.winner is player
    legal = game.legal_moves(position)
    squares = game.config.square_count
    hand_kinds = game.config.hand_kinds
    # 놓기의 출발은 `칸 수 + 손패 종류의 번호` 다.
    assert moves == [
        (move.source, move.target, move.stack)
        if isinstance(move, GungiMove)
        else (squares + hand_kinds.index(move.kind), move.target, False)
        for move in legal
    ]
    assert rules.encode(path) == game.encode(position).tobytes()
    board = path[-1][0]
    side = path[-1][1]
    for move, played in zip(legal, moves, strict=True):
        after = game.apply_move(position, move).engine_position
        assert rules.apply(board, side, played) == cells(game, after)


@pytest.mark.parametrize("variant", WITH_HANDS)
def test_the_rules_and_the_network_input_are_the_same(variant: str) -> None:
    game = Gungi(WITH_HANDS[variant])
    rules = rust_rules(game)
    for walk in walks(variant):
        for position in walk:
            assert_same_rules(game, rules, position)


def test_the_compared_positions_cover_the_special_cases() -> None:
    seen = [(name, position) for name in VARIANTS for walk in walks(name) for position in walk]
    boards = [(position, position.engine_position.board) for _, position in seen]

    assert {position.player for position, _ in boards} == set(Player)
    assert any(len(tower) == 2 for _, board in boards for tower in board)
    lances = [
        position
        for position, board in boards
        for tower in board
        for piece in tower[-1:]
        if piece.kind is PieceType.LANCE and piece.owner is position.engine_position.side
    ]
    assert {position.player for position in lances} == set(Player)
    # 반복 직전: 한 번 더 나오면 무승부인 판에서 아직 둘 수 있다.
    assert any(p.engine_position.earlier_occurrences == 1 for p, _ in boards)
    games = {name: Gungi(config) for name, config in VARIANTS.items()}
    reasons = {games[name].end_reason(position) for name, position in seen}
    assert reasons >= set(native.END_REASONS) - {native.EndReason.NO_LEGAL_MOVES}
    # 수 제한 직전의 국면.
    assert any(position.ply == 199 for _, position in seen)


def test_a_side_without_moves_loses() -> None:
    # 열 하나짜리 판에서 帥 와 兵 이 상대의 2단 탑에 막혀 둘 수가 없다.
    setup = (
        Placement(PieceType.MARSHAL, column=0, row=0),
        Placement(PieceType.PAWN, column=0, row=1),
    )
    game = Gungi(replace(NANO_GUNGI, width=1, height=4, setup=setup))
    text = game.render(game.initial_position())
    stuck = game.parse(text.replace("▽兵", "▽兵/▽兵"))

    assert game.end_reason(stuck) is native.EndReason.NO_LEGAL_MOVES
    assert_same_rules(game, rust_rules(game), stuck)


@pytest.mark.parametrize("size", [1, 5, 7, 8, 9, 100, 128, 129, 300])
def test_sums_are_added_in_the_numpy_order(size: int) -> None:
    for seed in range(20):
        values = np.random.default_rng(seed).standard_normal(size).tolist()
        assert gungi_rust.numpy_sum(values) == numpy_sum(values) == float(np.sum(values))


def test_the_middle_walks_cover_drops_stacks_and_both_sides() -> None:
    game = Gungi(MIDDLE_GUNGI)
    seen = [position for walk in walks("middle") for position in walk]
    legal = [(position, game.legal_moves(position)) for position in seen]

    assert {position.player for position, _ in legal} == set(Player)
    drops = [(p, move) for p, moves in legal for move in moves if isinstance(move, GungiDrop)]
    assert {move.kind for _, move in drops} == set(MIDDLE_GUNGI.hand_kinds)
    assert {p.player for p, _ in drops} == set(Player)
    # 놓아서 2단이 되는 수와, 손패가 모두 빈 국면과, 반복 직전이 있다.
    assert any(p.engine_position.board[move.target] for p, move in drops)
    assert any(not any(p.engine_position.hands) for p in seen)
    assert any(p.engine_position.earlier_occurrences == 1 for p in seen)
    assert any(game.end_reason(p) is native.EndReason.MARSHAL_CAPTURE for p in seen)


def test_a_board_that_came_back_with_other_hands_is_not_a_repeat() -> None:
    """놓았다가 잡혀 판만 같아진 경우. 판만 보면 앞서 나왔지만 손패가 달라 다른 국면이다."""
    game = Gungi(MIDDLE_GUNGI)
    rules = rust_rules(game)
    start = game.initial_position().engine_position
    # 손패에서 한 알 줄어든 뒤로는 같은 판이 같은 손패로 돌아온다. 말 수는 늘지 않는다.
    reduced = (start.hands[0][1:], start.hands[1])
    path = [start]
    for ply in range(1, 6):
        side = start.side if ply % 2 == 0 else start.side.opponent
        path.append(Position(start.board, side, ply, path[-1], hands=reduced))

    for node in path:
        assert_same_rules(game, rules, GungiPosition(node))
    # 2수째의 판은 처음과 같지만 손패가 달라 센 적이 없다. 판만 세면 1 이다.
    assert [node.earlier_occurrences for node in path] == [0, 0, 0, 1, 1, 2]
    assert game.end_reason(GungiPosition(path[5])) is native.EndReason.REPETITION


def test_positions_with_other_hands_are_different_in_the_answer_memory() -> None:
    """판과 차례가 같아도 손패가 다르면 답 기억에서 다른 국면이다."""
    game = Gungi(MIDDLE_GUNGI)
    start = game.initial_position().engine_position
    smaller = Position(start.board, start.side, 0, hands=(start.hands[0][1:], start.hands[1]))
    network = WavyNetwork(game.action_space_size)

    first, second = native.play_games(
        game,
        network,
        SelfPlayConfig(4, gumbel=GUMBEL),
        [(0, GungiPosition(start)), (0, GungiPosition(smaller))],
        parallel=2,
        cache=EvaluationCache(1_000),
    )

    # 첫 묶음에 두 국면이 모두 들어간다. 손패를 열쇠에 넣지 않으면 한 판으로 합쳐진다.
    assert network.sizes[0] == 2
    assert first.legal_masks[0].sum() != second.legal_masks[0].sum()


# 탐색


def assert_same_searches(
    game: Gungi, name: str, config: SelfPlayConfig, start: GungiPosition, seed: int
) -> int:
    """`start` 에서 끝까지 두며 수마다의 탐색을 비교한다. 둔 수의 개수를 돌려준다."""
    [played] = native.play_games(
        game, NETWORKS[name](game.action_space_size), config, [(seed, start)], parallel=1
    )
    assert config.gumbel is not None
    search = GumbelSearch(
        game,
        NETWORKS[name](game.action_space_size),
        simulations=config.simulations,
        config=config.gumbel,
        seed=seed,
    )
    position = start
    for number, action in enumerate(played.actions):
        result = search.search(position)
        assert result.chosen is not None
        assert action == game.action_index(result.chosen)
        assert played.visits[number].tolist() == list(result.visits)
        np.testing.assert_allclose(played.policies[number], result.policy, rtol=0, atol=CLOSE)
        assert played.root_values[number] == pytest.approx(result.value, abs=CLOSE)
        assert played.search_values[number] == pytest.approx(result.improved_value, abs=CLOSE)
        assert played.surprises[number] == pytest.approx(result.surprise, abs=CLOSE)
        position = game.apply_move(position, result.chosen)
    assert played.outcome is game.outcome(position)
    assert played.reason is game.end_reason(position)
    return len(played.actions)


@pytest.mark.parametrize("gumbel_scale", [0.0, 1.0])
@pytest.mark.parametrize("simulations", [1, 3, 16, 40])
@pytest.mark.parametrize("network", NETWORKS)
@pytest.mark.parametrize("variant", WITH_HANDS)
def test_every_search_of_a_game_is_the_same(
    variant: str, network: str, simulations: int, gumbel_scale: float
) -> None:
    game = Gungi(WITH_HANDS[variant])
    for seed, c_scale in enumerate([0.1, 0.4]):
        gumbel = replace(GUMBEL, gumbel_scale=gumbel_scale, c_scale=c_scale)
        config = SelfPlayConfig(simulations, gumbel=gumbel)
        walk = walks(variant)[seed]
        # 초기 국면이 아니라 걷다 만 국면에서 시작한다 (후수 차례 포함).
        start = walk[min(seed + 2, len(walk) - 2)]
        assert_same_searches(game, network, config, start, seed)


def near_the_end(game: Gungi, variant: str) -> list[GungiPosition]:
    """지나온 길이 긴 국면: 반복 직전과 수 제한 직전."""
    found = []
    for walk in walks(variant)[6:]:
        unfinished = [p for p in walk if game.outcome(p) is None]
        found.append(unfinished[-1])
        repeated = [p for p in unfinished if p.engine_position.earlier_occurrences == 1]
        found += repeated[-1:] + repeated[:1]
        limit = [p for p in unfinished if p.ply >= game.config.move_limit - 10]
        found += limit[:2]
    return found


@pytest.mark.parametrize("network", NETWORKS)
@pytest.mark.parametrize("variant", WITH_HANDS)
def test_searches_after_a_long_path_are_the_same(variant: str, network: str) -> None:
    game = Gungi(WITH_HANDS[variant])
    starts = near_the_end(game, variant)
    assert starts
    config = SelfPlayConfig(24, gumbel=GUMBEL)
    for seed, start in enumerate(starts):
        assert_same_searches(game, network, config, start, seed)


def test_the_long_paths_cover_the_repetition_and_the_move_limit() -> None:
    game = Gungi(VARIANTS["marshal-only"])
    starts = near_the_end(game, "marshal-only")

    assert any(p.engine_position.earlier_occurrences == 1 for p in starts)
    assert any(p.ply >= 190 for p in starts)
    ends = [
        native.play_games(
            game,
            WavyNetwork(game.action_space_size),
            SelfPlayConfig(4, gumbel=GUMBEL),
            [(0, start)],
            parallel=1,
        )[0].reason
        for start in starts
    ]
    assert native.EndReason.REPETITION in ends or native.EndReason.MOVE_LIMIT in ends


@pytest.mark.parametrize("considered", [1, 2, 3, 5, 16, 100])
def test_the_schedule_follows_the_number_of_considered_moves(considered: int) -> None:
    game = Gungi(MINI_GUNGI)
    gumbel = replace(GUMBEL, considered=considered, c_visit=10.0)
    for simulations in (2, 7, 33, 100):
        config = SelfPlayConfig(simulations, gumbel=gumbel)
        # 수 제한 직전에서 시작해 몇 수만 본다.
        start = replace_ply(game, 196)
        assert_same_searches(game, "wavy", config, start, considered)


def replace_ply(game: Gungi, ply: int) -> GungiPosition:
    text = game.render(game.initial_position()).replace("ply: 0", f"ply: {ply}")
    return game.parse(text)


# 자가 대국


def random_starts(game: Gungi, count: int) -> list[GungiPosition | None]:
    """초기 국면과, 무작위로 몇 수 둔 국면(지나온 길이 있다)."""
    starts: list[GungiPosition | None] = []
    rng = random.Random(7)
    while len(starts) < count:
        position = game.initial_position()
        for _ in range(rng.randint(0, 8)):
            moves = game.legal_moves(position)
            if not moves:
                break
            position = game.apply_move(position, rng.choice(moves))
        if game.outcome(position) is None:
            starts.append(None if len(starts) % 3 == 0 else position)
    return starts


def assert_close(one, other) -> None:
    """수, 최종 국면(지나온 길까지), 결과는 똑같고 실수 값만 1e-6 까지 다를 수 있다."""
    assert one.episode == other.episode
    for a, b in zip(one.samples, other.samples, strict=True):
        np.testing.assert_array_equal(a.board, b.board)
        np.testing.assert_array_equal(a.policy.indices, b.policy.indices)
        assert a.board.dtype == b.board.dtype
        assert a.policy.indices.dtype == b.policy.indices.dtype
        assert a.policy.probabilities.dtype == b.policy.probabilities.dtype
        np.testing.assert_allclose(
            a.policy.probabilities, b.policy.probabilities, rtol=0, atol=CLOSE
        )
        assert a.value == b.value
        assert a.short_values == pytest.approx(b.short_values, abs=CLOSE)
        assert a.search_value == pytest.approx(b.search_value, abs=CLOSE)
        assert a.surprise == pytest.approx(b.surprise, abs=CLOSE)
        assert (a.opponent_policy is None) == (b.opponent_policy is None)
        if a.opponent_policy is not None and b.opponent_policy is not None:
            np.testing.assert_array_equal(a.opponent_policy.indices, b.opponent_policy.indices)
            np.testing.assert_allclose(
                a.opponent_policy.probabilities,
                b.opponent_policy.probabilities,
                rtol=0,
                atol=CLOSE,
            )


@pytest.mark.parametrize("remembered", [0, 3, 40, 10_000])
@pytest.mark.parametrize("parallel", [1, 4])
@pytest.mark.parametrize("variant", ["nano", "mini", "marshal-only"])
def test_the_self_play_is_the_same(variant: str, parallel: int, remembered: int) -> None:
    game = Gungi(VARIANTS[variant])
    config = SelfPlayConfig(12, gumbel=GUMBEL)
    games = list(enumerate([*random_starts(game, 9), walks(variant)[0][-1]]))
    played = []
    for player in (play_self_play_episodes, native.play_self_play_episodes):
        network = WavyNetwork(game.action_space_size)
        memory = EvaluationCache(remembered) if remembered else None
        results = player(
            game, network, config, games, parallel=parallel, cache=memory, extras=EXTRAS
        )
        counts = None if memory is None else (memory.asked, memory.evaluated)
        played.append((results, network.sizes, counts))

    (expected, sizes, counts), (results, rust_sizes, rust_counts) = played
    assert len(results) == len(games)
    for one, other in zip(expected, results, strict=True):
        assert_close(one, other)
    # 끝난 국면에서 시작한 대국에는 수가 없다.
    assert results[-1].episode.moves == ()
    # 신경망에 묻는 묶음의 크기까지 같다 — 답을 기억하고 잊는 순서가 같다.
    assert rust_sizes == sizes
    assert rust_counts == counts


@pytest.mark.parametrize("remembered", [0, 40, 10_000])
def test_the_self_play_with_hands_is_the_same(remembered: int) -> None:
    """미들 군의: 놓기가 섞인 수와 순서, 답 기억, 지나온 길이 있는 시작 국면이 Python 과 같다."""
    game = Gungi(MIDDLE_GUNGI)
    config = SelfPlayConfig(8, gumbel=GUMBEL)
    games = list(enumerate([*random_starts(game, 4), walks("middle")[0][-1]]))
    played = []
    for player in (play_self_play_episodes, native.play_self_play_episodes):
        network = WavyNetwork(game.action_space_size)
        memory = EvaluationCache(remembered) if remembered else None
        results = player(game, network, config, games, parallel=3, cache=memory, extras=EXTRAS)
        counts = None if memory is None else (memory.asked, memory.evaluated)
        played.append((results, network.sizes, counts))

    (expected, sizes, counts), (results, rust_sizes, rust_counts) = played
    for one, other in zip(expected, results, strict=True):
        assert_close(one, other)
    assert any(isinstance(move, GungiDrop) for one in results for move in one.episode.moves)
    assert rust_sizes == sizes
    assert rust_counts == counts


def test_the_self_play_is_the_same_with_a_real_network() -> None:
    game = Gungi(MINI_GUNGI)
    torch.manual_seed(0)
    network = ResNet(game.tensor_shape, game.action_space_size, ResNetConfig(1, 8)).eval()
    config = SelfPlayConfig(40, gumbel=replace(GUMBEL, c_scale=0.4))
    games = list(enumerate(random_starts(game, 4)))

    expected = play_self_play_episodes(
        game, network, config, games, parallel=3, cache=EvaluationCache(500), extras=EXTRAS
    )
    played = native.play_self_play_episodes(
        game, network, config, games, parallel=3, cache=EvaluationCache(500), extras=EXTRAS
    )

    for one, other in zip(expected, played, strict=True):
        assert_close(one, other)


def test_extras_are_left_only_when_asked() -> None:
    game = Gungi(NANO_GUNGI)
    config = SelfPlayConfig(4, gumbel=GUMBEL)

    [result] = native.play_self_play_episodes(
        game, PerBoardNetwork(game.action_space_size), config, [(0, None)], parallel=1
    )

    for sample in result.samples:
        assert sample.opponent_policy is None
        assert sample.short_values == ()
        assert sample.search_value is None
        assert sample.surprise is None


def test_games_are_taken_only_when_a_seat_opens() -> None:
    game = Gungi(NANO_GUNGI)
    taken: list[int] = []

    def games():
        for seed in range(6):
            taken.append(seed)
            yield seed, None

    class Watching(PerBoardNetwork):
        most = 0

        def __call__(self, boards):
            if not self.sizes:
                self.most = len(taken)
            return super().__call__(boards)

    network = Watching(game.action_space_size)
    native.play_games(game, network, SelfPlayConfig(4, gumbel=GUMBEL), games(), parallel=2)

    assert network.most == 2
    assert taken == list(range(6))


@pytest.mark.parametrize("remembered", [0, 10_000])
def test_two_workers_play_the_same_games_as_one(remembered: int) -> None:
    game = Gungi(NANO_GUNGI)
    network = PerBoardModule(game.action_space_size).eval()
    config = TrainingConfig(
        self_play=SelfPlayConfig(8, gumbel=GUMBEL),
        episodes_per_generation=1,
        buffer_generations=1,
        steps_per_generation=1,
        batch_size=1,
        parallel_games=3,
        evaluation_cache=remembered,
        self_play_engine="rust",
        opponent_policy_weight=0.15,
        short_value_weight=0.6,
        value_mix=0.25,
        surprise_fraction=0.5,
    )
    games = list(enumerate(random_starts(game, 7)))
    player = self_player(game, config)
    with SelfPlayWorkers(game, network, config, player=player) as alone:
        one, one_stats = alone.play(games)
    two_workers = replace(config, self_play_workers=2)
    with SelfPlayWorkers(game, network, two_workers, player=player) as workers:
        two, two_stats = workers.play(games)
    python = replace(config, self_play_engine="python")
    with SelfPlayWorkers(game, network, python) as workers:
        expected, expected_stats = workers.play(games)

    for a, b, c in zip(expected, one, two, strict=True):
        assert_close(a, b)
        assert_close(a, c)
    assert one_stats == expected_stats
    assert two_stats.asked == expected_stats.asked


# 고르기


def test_the_rust_module_tells_how_to_build_it_when_missing(monkeypatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "gungi_rust", None)

    with pytest.raises(RustModuleMissing, match=r"scripts\.build_rust"):
        native.check_playable(Gungi(NANO_GUNGI), SelfPlayConfig(4, gumbel=GUMBEL))


def test_only_the_gumbel_search_of_gungi_is_played_in_rust() -> None:
    with pytest.raises(ValueError, match="군의"):
        native.check_playable(TicTacToe(), SelfPlayConfig(4, gumbel=GUMBEL))
    with pytest.raises(ValueError, match="Gumbel"):
        native.check_playable(Gungi(NANO_GUNGI), NANO_GUNGI_SELF_PLAY)


def test_a_variant_with_hands_is_played_in_rust() -> None:
    game = Gungi(MIDDLE_GUNGI)
    native.check_playable(game, SelfPlayConfig(4, gumbel=GUMBEL))
    rules = rust_rules(game)
    # 손패가 없어도 새 말을 안다.
    rust_rules(Gungi(replace(MIDDLE_GUNGI, hand=())))
    assert rules.evaluate(path_nodes(game, game.initial_position().engine_position))[0] == 0


def test_a_hand_of_too_many_kinds_is_refused() -> None:
    kinds = (PieceType.MAJOR_GENERAL, PieceType.LANCE, PieceType.RIDER, PieceType.SAMURAI)
    config = replace(MIDDLE_GUNGI, hand=(*kinds, PieceType.NINJA))
    with pytest.raises(ValueError, match="손패"):
        rust_rules(Gungi(config))


def test_the_python_engine_is_the_default() -> None:
    config = TrainingConfig(
        self_play=SelfPlayConfig(4, gumbel=GUMBEL),
        episodes_per_generation=1,
        buffer_generations=1,
        steps_per_generation=1,
        batch_size=1,
    )
    game = Gungi(NANO_GUNGI)

    assert self_player(game, config) is play_self_play_episodes
    rust = replace(config, self_play_engine="rust")
    assert self_player(game, rust) is native.play_self_play_episodes
    # 설정과 두는 쪽이 어긋난 채 조용히 Python 으로 두지 않는다.
    with pytest.raises(ValueError, match="rust"):
        SelfPlayWorkers(game, PerBoardModule(game.action_space_size), rust)
    with pytest.raises(ValueError, match="엔진"):
        replace(config, self_play_engine="java")
    with pytest.raises(ValueError, match="Gumbel"):
        replace(config, self_play=NANO_GUNGI_SELF_PLAY, self_play_engine="rust")


@pytest.mark.parametrize(
    "path",
    [
        [],
        [([0] * 5, 0, 0)],
        [([0] * 12, 2, 0)],
        [([255] + [0] * 11, 0, 0)],
        # 2단까지인데 3단인 탑.
        [([0x010101] + [0] * 11, 0, 0)],
        # 아래가 빈 탑.
        [([0x0100] + [0] * 11, 0, 0)],
    ],
)
def test_a_wrong_path_is_refused(path) -> None:
    rules = rust_rules(Gungi(NANO_GUNGI))
    with pytest.raises(ValueError):
        rules.evaluate(path)


def test_mini_trains_with_every_method_in_rust_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(SETUPS, "mini-gungi", small("mini-gungi"))
    options = ["--game", "mini-gungi", "--checkpoint-dir", str(tmp_path), *METHODS]
    options += ["--self-play-engine", "rust", "--self-play-workers", "1"]
    options += ["--blocks", "1", "--channels", "8", "--initial-start-fraction", "1.0"]

    assert main([*options, "--generations", "2"]) == 0

    config, *generations = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert config["training"]["self_play_engine"] == "rust"
    assert len(generations) == 2
    assert {"loss/soft_policy", "loss/opponent_policy", "loss/short_value_3"} <= set(generations[1])
    # 다른 엔진으로는 잇지 않는다.
    python = [option if option != "rust" else "python" for option in options]
    with pytest.raises(SystemExit):
        main([*python, "--generations", "3", "--resume"])
    assert main([*options, "--generations", "3", "--resume"]) == 0
    assert checkpoint_path(tmp_path, 3).is_file()
