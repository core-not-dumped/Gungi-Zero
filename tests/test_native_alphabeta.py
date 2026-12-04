"""Rust 로 옮긴 탐색 AI(`eval.alphabeta`)가 Python 과 같은 수를 두는지 (ADR-0012).

Python 이 정답지다. 최고 점수의 수들이 같은 목록(`legal_moves` 의 순서)이어야 하고, 시드가 같으면
고르는 수도 같다. 컴파일한 모듈이 없으면 로컬에서는 건너뛰고 CI 에서는 실패한다.
"""

import os

import pytest

from games.mini_gungi import Gungi, GungiPosition
from native.alphabeta import NativeAlphaBetaAI
from scripts.shared.material import MIDDLE_PIECE_VALUES, PIECE_VALUES, gungi_search_ai
from tests.test_native import walks
from tests.test_position_cost import WITH_HANDS

try:
    import gungi_rust  # noqa: F401
except ImportError:
    if os.environ.get("CI"):
        raise
    pytest.skip("Rust 모듈을 빌드하지 않았다", allow_module_level=True)

# 깊이마다 비교하는 국면의 간격. 깊이가 깊을수록 Python 이 느려 드물게 본다.
STRIDE = {1: 1, 2: 3, 3: 11}


def values_of(variant: str):
    return MIDDLE_PIECE_VALUES if variant == "middle" else PIECE_VALUES


def sampled(variant: str, depth: int) -> list[GungiPosition]:
    return [position for walk in walks(variant) for position in walk[:: STRIDE[depth]]]


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("variant", WITH_HANDS)
def test_the_best_moves_are_the_same_as_in_python(variant: str, depth: int) -> None:
    game = Gungi(WITH_HANDS[variant])
    values = values_of(variant)
    python = gungi_search_ai(game, depth, 0, values)
    native = NativeAlphaBetaAI(game, depth, values, seed=0)

    for position in sampled(variant, depth):
        if game.outcome(position) is not None:
            continue
        assert native.best_moves(position) == python.best_moves(position)


@pytest.mark.parametrize("variant", ["mini", "middle"])
def test_the_chosen_moves_follow_the_seed_like_python(variant: str) -> None:
    game = Gungi(WITH_HANDS[variant])
    values = values_of(variant)
    python = gungi_search_ai(game, 2, 7, values)
    native = NativeAlphaBetaAI(game, 2, values, seed=7)

    for position in walks(variant)[0][:30]:
        if game.outcome(position) is not None:
            continue
        assert native.choose(position) == python.choose(position)


def test_a_finished_position_has_no_move_to_choose() -> None:
    game = Gungi(WITH_HANDS["mini"])
    ended = walks("mini")[0][-1]
    assert game.outcome(ended) is not None

    with pytest.raises(ValueError, match="합법수"):
        NativeAlphaBetaAI(game, 1, PIECE_VALUES, seed=0).best_moves(ended)


def test_a_depth_below_one_and_a_missing_value_are_refused() -> None:
    game = Gungi(WITH_HANDS["middle"])
    with pytest.raises(ValueError, match="깊이"):
        NativeAlphaBetaAI(game, 0, MIDDLE_PIECE_VALUES, seed=0)
    # 미들의 말 종류에 가치가 없다.
    with pytest.raises(KeyError):
        NativeAlphaBetaAI(game, 1, PIECE_VALUES, seed=0)


@pytest.mark.parametrize("variant", ["mini", "middle"])
def test_the_panel_builds_the_rust_search_ai_from_the_games_values(variant: str) -> None:
    from scripts.shared.players import search_player
    from scripts.shared.setups import SETUPS

    setup = SETUPS[f"{variant}-gungi"]
    game = Gungi(WITH_HANDS[variant])
    rust = search_player(setup, 2, seed=5, engine="rust")
    python = search_player(setup, 2, seed=5)

    assert isinstance(rust, NativeAlphaBetaAI) and rust.depth == 2
    for position in walks(variant)[0][:12]:
        if game.outcome(position) is None:
            assert rust.choose(position) == python.choose(position)
