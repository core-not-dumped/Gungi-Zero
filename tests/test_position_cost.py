"""국면 하나의 비용을 줄인 구현이 단순한 기준 구현과 같은 답을 내는지 (3단계, ADR-0008).

기준 구현은 이 파일에 둔다. 반복 횟수는 경로를 끝까지 걸어 세고, 텐서는 칸마다 평면을 새로
채운다. 랜덤 대국의 국면과, 반복 직전·수 제한 직전까지 가는 긴 경로의 국면에서 대조한다 —
반복 횟수를 이어서 세는 변경은 짧은 대국에서 드러나지 않을 수 있다.
"""

import pickle
import random
from dataclasses import replace

import numpy as np
import pytest

from ai.self_play import play_self_play_episodes
from engine.position import Position
from games.base import Outcome, Player
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import (
    MARSHAL_ONLY,
    MINI_GUNGI,
    PLANE_TIERS,
    SINGLE_TIER,
    EndReason,
    Gungi,
    GungiPosition,
)
from games.nano_gungi import NANO_GUNGI
from scripts.shared.hyperparameters import NANO_GUNGI_SELF_PLAY
from tests.test_batched import PerBoardNetwork, assert_same

VARIANTS = {
    "marshal-only": MARSHAL_ONLY,
    "single-tier": SINGLE_TIER,
    "nano": NANO_GUNGI,
    "mini": MINI_GUNGI,
}
WITH_HANDS = {**VARIANTS, "middle": MIDDLE_GUNGI}


def reference_earlier_occurrences(position: Position) -> int:
    """경로를 끝까지 걸어 이 판 + 차례 + 손패가 앞서 나온 횟수를 센다."""
    key = (position.board, position.side, position.hands)
    earlier = position.previous
    count = 0
    while earlier is not None:
        count += (earlier.board, earlier.side, earlier.hands) == key
        earlier = earlier.previous
    return count


def reference_encode(game: Gungi, position: GungiPosition) -> np.ndarray:
    """칸마다 평면을 새로 채우는 텐서."""
    config = game_config(game)
    tensor = np.zeros(game.tensor_shape, dtype=np.float32)
    engine_position = position.engine_position
    mover = engine_position.side
    rotated = position.player is Player.SECOND
    for square, tower in enumerate(engine_position.board):
        seen_at = game.geometry.rotate(square) if rotated else square
        column, row = game.geometry.column_and_row(seen_at)
        for tier, piece in enumerate(tower):
            owner = 0 if piece.owner is mover else 1
            kinds = config.kinds
            plane = (owner * len(kinds) + kinds.index(piece.kind)) * PLANE_TIERS + tier
            tensor[plane, row, column] = 1.0
    plane = 2 * len(config.kinds) * PLANE_TIERS
    hands = engine_position.hands[::-1] if rotated else engine_position.hands
    for hand in hands:
        for kind in dict.fromkeys(config.hand):
            tensor[plane] = hand.count(kind) / config.hand.count(kind)
            plane += 1
    tensor[-2] = reference_earlier_occurrences(engine_position) / (config.repetition_limit - 1)
    tensor[-1] = position.ply / config.move_limit
    return tensor


def game_config(game: Gungi):
    return game._config


def reference_end_reason(game: Gungi, position: GungiPosition) -> EndReason | None:
    """판만 보는 종료(帥 잡기, 합법수 없음) 다음에 경로를 걸어 센 반복, 그다음 수 제한."""
    config = game_config(game)
    if game.board_outcome(position) is not None:
        return game.end_reason(pathless(game, position))
    if reference_earlier_occurrences(position.engine_position) + 1 >= config.repetition_limit:
        return EndReason.REPETITION
    if position.ply >= config.move_limit:
        return EndReason.MOVE_LIMIT
    return None


def pathless(game: Gungi, position: GungiPosition) -> GungiPosition:
    """판·차례·ply 는 같고 경로가 없는 국면. 반복으로 끝나지 않는다."""
    return game.parse(game.render(position))


def random_walk(game: Gungi, seed: int) -> list[GungiPosition]:
    """끝날 때까지 무작위로 둔 대국의 국면 전부."""
    rng = random.Random(seed)
    position = game.initial_position()
    reached = [position]
    while moves := game.legal_moves(position):
        position = game.apply_move(position, rng.choice(moves))
        reached.append(position)
    return reached


def long_walk(game: Gungi, seed: int) -> list[GungiPosition]:
    """끝나지 않는 수를 골라 될 수 있는 한 오래 둔 대국의 국면 전부.

    帥 만 있는 변형에서는 반복 직전의 판을 수없이 지나 수 제한까지 간다.
    """
    rng = random.Random(seed)
    position = game.initial_position()
    reached = [position]
    while moves := game.legal_moves(position):
        children = [game.apply_move(position, move) for move in moves]
        going = [child for child in children if game.outcome(child) is None]
        position = rng.choice(going or children)
        reached.append(position)
    return reached


def assert_same_as_reference(game: Gungi, position: GungiPosition) -> None:
    engine_position = position.engine_position
    assert engine_position.earlier_occurrences == reference_earlier_occurrences(engine_position)
    reason = reference_end_reason(game, position)
    assert game.end_reason(position) is reason
    if reason is None:
        assert game.outcome(position) is None
        assert game.legal_moves(position) == game.legal_moves(pathless(game, position))
    else:
        assert isinstance(game.outcome(position), Outcome)
        assert game.legal_moves(position) == ()
    np.testing.assert_array_equal(game.encode(position), reference_encode(game, position))
    canonical = game.canonical(position)
    np.testing.assert_array_equal(game.encode(canonical), game.encode(position))
    assert game.render(canonical) == game.render(game.canonical(pathless(game, position)))
    assert canonical.engine_position.earlier_occurrences == engine_position.earlier_occurrences
    for move in game.legal_moves(position):
        index = game.action_index(move)
        assert game.move_from_action_index(index) == move
        canonical_index = game.to_canonical_action_index(position, index)
        assert game.from_canonical_action_index(position, canonical_index) == index


def assert_same_identity(game: Gungi, position: GungiPosition) -> None:
    """경로까지 같은 국면은 같고 해시도 같다. 경로만 다른 국면은 다르다."""
    for copy in (pickle.loads(pickle.dumps(position)), rotated_twice(position)):
        assert copy == position
        assert hash(copy) == hash(position)
        assert copy.engine_position.earlier_occurrences == (
            position.engine_position.earlier_occurrences
        )
    if position.ply > 0:
        assert pathless(game, position) != position


def rotated_twice(position: GungiPosition) -> GungiPosition:
    return GungiPosition(position.engine_position.rotated().rotated())


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("variant", WITH_HANDS)
def test_random_games_match_the_reference(variant: str, seed: int) -> None:
    game = Gungi(WITH_HANDS[variant])
    reached = random_walk(game, seed)
    for position in reached:
        assert_same_as_reference(game, position)
    assert_same_identity(game, reached[-1])


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("variant", WITH_HANDS)
def test_long_games_near_repetition_and_the_move_limit_match_the_reference(
    variant: str, seed: int
) -> None:
    game = Gungi(WITH_HANDS[variant])
    reached = long_walk(game, seed)
    for position in reached:
        assert_same_as_reference(game, position)
    for position in reached[-3:]:
        assert_same_identity(game, position)


def test_the_marshals_alone_walk_up_to_the_move_limit_past_many_near_repetitions() -> None:
    game = Gungi(MARSHAL_ONLY)
    reached = long_walk(game, 0)

    assert game.end_reason(reached[-1]) is EndReason.MOVE_LIMIT
    near = [p for p in reached if p.engine_position.earlier_occurrences == 1]
    assert len(near) > 20


def test_a_long_path_keeps_its_count_through_rotation_and_pickling() -> None:
    game = Gungi(replace(MINI_GUNGI, move_limit=5000, repetition_limit=5000))
    position = game.initial_position()
    for move in ["b2-b3", "d4-d3", "b3-b2", "d3-d4"] * 500:
        position = game.apply_move(position, game.parse_move(move))

    assert_same_as_reference(game, position)
    assert_same_identity(game, position)
    assert position.engine_position.earlier_occurrences == 500


def test_a_path_on_which_pieces_appear_is_refused() -> None:
    # 반복 횟수는 잡기 앞을 보지 않는다. 말이 더해지는 경로는 수로 만들 수 없어 받지 않는다.
    game = Gungi(NANO_GUNGI)
    full = game.initial_position().engine_position
    fewer = game.parse(game.render(game.initial_position()).replace("▲兵", ".")).engine_position

    with pytest.raises(ValueError):
        Position(board=full.board, side=full.side.opponent, ply=1, previous=fewer)


@pytest.mark.parametrize("config", [NANO_GUNGI, MARSHAL_ONLY], ids=["nano", "marshal-only"])
def test_self_play_is_the_same_when_repetitions_are_counted_by_walking_the_path(
    config, monkeypatch: pytest.MonkeyPatch
) -> None:
    game = Gungi(config)
    self_play = replace(NANO_GUNGI_SELF_PLAY, simulations=12)
    games = [(seed, None) for seed in range(6)]
    fast = play_self_play_episodes(
        game, PerBoardNetwork(game.action_space_size), self_play, games, parallel=3
    )
    monkeypatch.setattr(Position, "_find_earlier_occurrences", reference_earlier_occurrences)

    walked = play_self_play_episodes(
        Gungi(config), PerBoardNetwork(game.action_space_size), self_play, games, parallel=3
    )

    for one, other in zip(fast, walked, strict=True):
        assert_same(one, other)
