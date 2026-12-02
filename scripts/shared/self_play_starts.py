"""자가 대국의 시작 판을 고르는 규칙 (ADR-0007). 학습의 합성 루트가 만들어 주입한다.

**풀이를 쓰지 않는다.** 이론값이나 DTM 으로 고르면 정답이 학습에 새어 들어가, 정답이 없는
게임의 학습을 대신 시험하지 못한다.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Collection, Hashable
from functools import lru_cache
from typing import Any, cast

from eval.reachable import reachable_positions
from games.base import Game, MoveT, PositionT


# 가장 최근의 게임 하나만 둔다. 상태 목록이 커서 여러 게임의 것을 함께 두지 않는다.
@lru_cache(maxsize=1)
def _unfinished_positions(game: Game[PositionT, MoveT]) -> list[PositionT]:
    return [position for position in reachable_positions(game) if game.outcome(position) is None]


def mixed_starts(
    game: Game[PositionT, MoveT], *, initial_fraction: float
) -> Callable[[random.Random], PositionT]:
    """`initial_fraction` 의 확률로 초기 국면을, 아니면 도달 가능하고 끝나지 않은 상태에서 균등하게
    뽑은 국면을 고르는 함수. 국면은 상태마다 가장 짧은 경로로 닿은 하나라 그 경로와 `ply` 가
    남는다.

    만들 때 도달 가능한 상태를 모두 돌아 메모리에 둔다 (나노 군의는 몇 분). 같은 프로세스에서
    같은 `game` 으로 다시 만들면 앞에서 돈 것을 쓴다.
    """
    initial = game.initial_position()
    unfinished = cast("list[PositionT]", _unfinished_positions(game))

    def choose(rng: random.Random) -> PositionT:
        if rng.random() < initial_fraction:
            return initial
        return rng.choice(unfinished)

    return choose


def random_walk_starts(
    game: Game[PositionT, MoveT],
    *,
    initial_fraction: float,
    plies: tuple[int, int],
    exclude: Collection[Hashable] = (),
) -> Callable[[random.Random], PositionT]:
    """`initial_fraction` 의 확률로 초기 국면을, 아니면 초기 국면에서 `plies` 범위의 수만큼 무작위로
    둔 판을 고르는 함수. 끝난 판과 `board_key` 가 `exclude` 에 있는 판은 다시 뽑는다. 상태를 다 돌지
    않아 미니 군의처럼 큰 게임에 쓴다. 0수를 둔 판은 초기 국면이다."""
    initial = game.initial_position()

    def walk(rng: random.Random) -> PositionT:
        while True:
            position = initial
            for _ in range(rng.randint(*plies)):
                if game.outcome(position) is not None:
                    break
                position = game.apply_move(position, rng.choice(game.legal_moves(position)))
            if game.outcome(position) is None and game.board_key(position) not in exclude:
                return position

    def choose(rng: random.Random) -> PositionT:
        if rng.random() < initial_fraction:
            return initial
        return walk(rng)

    return choose


def self_play_start(setup: Any) -> Callable[[random.Random], Any] | None:
    """`setup`(`scripts.shared.setups.GameSetup`)의 자가 대국 시작 판 규칙. 초기 국면만이면 `None`.

    무작위로 걷는 게임은 시험 시작 판(ADR-0010)과 같은 판을 뺀다 — 완료를 판정하는 판을 학습에서
    미리 겪지 않게 한다.
    """
    fraction = setup.initial_start_fraction
    if fraction == 1:
        return None
    if setup.start_walk_plies is None:
        return mixed_starts(setup.game, initial_fraction=fraction)
    return random_walk_starts(
        setup.game,
        initial_fraction=fraction,
        plies=setup.start_walk_plies,
        exclude=excluded_board_keys(setup),
    )


def excluded_board_keys(setup: Any) -> set[Hashable]:
    """자가 대국을 시작하지 않는 판의 `board_key`: 완료를 판정하는 시험 시작 판(ADR-0010)."""
    # 시작 판 묶음은 게임 설정을 쓰므로 여기서 읽는다.
    from scripts.shared.openings import OPENING_SET_GAMES, TEST_OPENINGS, opening_set

    if setup.name not in OPENING_SET_GAMES:
        return set()
    return {setup.game.board_key(position) for position in opening_set(setup, TEST_OPENINGS)}
