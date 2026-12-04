"""탐색 AI (ADR-0010). 바깥에서 보이는 것: 고른 수, 루트 점수, 시드."""

import random
from dataclasses import replace

import pytest

from eval.alphabeta import WIN, AlphaBetaAI, root_scores
from games.mini_gungi import MARSHAL_ONLY, MINI_GUNGI, Gungi
from games.tictactoe import TicTacToe
from scripts.shared.material import captures_first, material

MINI = Gungi(MINI_GUNGI)

MARSHAL_IN_ONE = """\
     a       b       c       d       e
 5   .       .      ▽帥      .       .
 4   .       .       .       .       .
 3   .       .       .       .       .
 2   .       .       .       .       .
 1  ▲帥      .      ▲大      .       .
차례: ▲   ply: 10
"""

# 랜덤 대국에서 찾은 판. 깊이 1 로는 帥 를 잡지 못하고, 깊이 3 이면 2수 강제승이다.
WIN_IN_TWO = """\
     a       b       c       d       e
 5   .       .      ▽帥     ▽大      .
 4   .       .       .       .       .
 3   .      ▽兵      .      ▽兵      .
 2  ▽槍     ▲兵      .       .       .
 1  ▲大      .      ▲帥     ▲兵      .
차례: ▽   ply: 11
"""

# 帥 를 b4·b5·c3·d3 로 옮기면 바로 잡힌다. 말 가치로는 그 수들이 다른 수와 같다.
LOSS_IN_ONE = """\
     a       b       c       d       e
 5   .       .       .      ▽大      .
 4   .       .      ▽帥      .       .
 3   .    ▲兵/▽兵    .       .       .
 2  ▽槍      .      ▲帥      .       .
 1   .       .      ▲大     ▽兵      .
차례: ▽   ply: 19
"""


def search(depth: int, seed: int = 0) -> AlphaBetaAI:
    return AlphaBetaAI(MINI, depth, evaluate=material, order=captures_first, seed=seed)


def names(moves) -> set[str]:
    return {MINI.render_move(move) for move in moves}


def test_the_marshal_is_captured_at_depth_one() -> None:
    position = MINI.parse(MARSHAL_IN_ONE)

    assert names(search(1).best_moves(position)) == {"c1-c5"}


def test_a_win_in_two_is_found_at_depth_three() -> None:
    position = MINI.parse(WIN_IN_TWO)
    shallow = root_scores(MINI, position, 1, evaluate=material)
    assert max(score for _, score in shallow) < WIN - 1

    scores = dict(root_scores(MINI, position, 3, evaluate=material, order=captures_first))

    best = search(3).best_moves(position)
    assert all(scores[move] == WIN - 3 for move in best)


def test_a_loss_in_one_is_avoided_at_depth_two() -> None:
    position = MINI.parse(LOSS_IN_ONE)
    losing = {"c4-b4", "c4-b5", "c4-c3", "c4-d3"}
    # 한 수만 보면 帥 를 내주는 수도 최고 점수다.
    assert names(search(1).best_moves(position)) & losing

    best = names(search(2).best_moves(position))

    assert best and not best & losing


def minimax(game, position, depth: int, evaluate, distance: int = 0) -> float:
    """가지치기 없는 기준."""
    outcome = game.outcome(position)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return (WIN - distance) * (1 if outcome.winner is position.player else -1)
    if depth == 0:
        return evaluate(position)
    return max(
        -minimax(game, game.apply_move(position, move), depth - 1, evaluate, distance + 1)
        for move in game.legal_moves(position)
    )


def positions_along(game, moves: int, seed: int):
    rng = random.Random(seed)
    position = game.initial_position()
    found = [position]
    for _ in range(moves):
        if game.outcome(position) is not None:
            break
        position = game.apply_move(position, rng.choice(game.legal_moves(position)))
        if game.outcome(position) is None:
            found.append(position)
    return found


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_pruning_gives_the_minimax_scores_on_tictactoe(depth: int) -> None:
    game = TicTacToe()
    for position in positions_along(game, 6, seed=depth):
        expected = [
            (move, -minimax(game, game.apply_move(position, move), depth - 1, lambda p: 0.0, 1))
            for move in game.legal_moves(position)
        ]
        assert root_scores(game, position, depth, evaluate=lambda p: 0.0) == expected


@pytest.mark.parametrize("config", [MARSHAL_ONLY, replace(MINI_GUNGI, move_limit=12)])
def test_pruning_and_move_order_give_the_minimax_scores_on_small_gungi(config) -> None:
    game = Gungi(config)
    for position in positions_along(game, 8, seed=1)[::3]:
        expected = [
            (move, -minimax(game, game.apply_move(position, move), 1, material, 1))
            for move in game.legal_moves(position)
        ]
        assert root_scores(game, position, 2, evaluate=material) == expected
        assert root_scores(game, position, 2, evaluate=material, order=captures_first) == expected


def test_the_same_seed_plays_the_same_move_and_ties_are_drawn_by_the_seed() -> None:
    start = MINI.initial_position()
    # 처음 판에서 한 수로는 말을 잡을 수 없어 모든 수가 같은 점수다.
    assert len(search(1).best_moves(start)) == len(MINI.legal_moves(start))

    assert search(1, seed=4).choose(start) == search(1, seed=4).choose(start)
    assert len({search(1, seed=seed).choose(start) for seed in range(10)}) > 1


def test_a_depth_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="깊이"):
        AlphaBetaAI(MINI, 0, evaluate=material)


def test_the_composition_root_offers_the_search_ai_only_without_a_solution() -> None:
    from scripts.shared.players import search_player
    from scripts.shared.setups import SETUPS

    for name in ("mini-gungi", "middle-gungi"):
        assert search_player(SETUPS[name], 1, seed=0).depth == 1
    for name in ("nano-gungi", "tictactoe"):
        with pytest.raises(ValueError, match="탐색 AI"):
            search_player(SETUPS[name], 1, seed=0)


def test_an_unknown_search_engine_is_refused() -> None:
    from scripts.shared.players import search_player
    from scripts.shared.setups import SETUPS

    with pytest.raises(ValueError, match="탐색 AI 의 엔진"):
        search_player(SETUPS["mini-gungi"], 1, seed=0, engine="c++")
