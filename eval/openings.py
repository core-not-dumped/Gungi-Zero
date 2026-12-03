"""풀이가 없는 게임에서 실력을 재는 대국의 시작 판.

풀 수 있는 게임은 풀이에서 뽑은 시험 판을 쓴다. 여기는 `Game` 만으로, 몇 수 안에 승패가 정해지는
판을 걸러 낸다 — 그런 판은 두는 쪽의 실력을 가르지 못한다.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Iterable, Iterator
from itertools import islice

from games.base import Game, MoveT, PositionT

# 시작 판 하나를 찾으려고 무작위로 걸어 보는 횟수의 상한 (평균).
_TRIES_PER_OPENING = 200


def forced_result(
    game: Game[PositionT, MoveT],
    position: PositionT,
    depth: int,
    alpha: int = -1,
    beta: int = 1,
) -> int:
    """`depth` 수 안에 강제되는 승패. 둘 차례인 쪽이 이기면 1, 지면 -1, 정해지지 않거나 비기면 0.

    값이 셋뿐인 알파베타다. 창 `(alpha, beta)` 를 열어 두고 부르면(기본) 가지를 모두 본 값과 같다.
    """
    outcome = game.outcome(position)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return 1 if outcome.winner is position.player else -1
    if depth == 0:
        return 0
    best = -1
    for move in game.legal_moves(position):
        child = game.apply_move(position, move)
        best = max(best, -forced_result(game, child, depth - 1, -beta, -alpha))
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def opening_candidates(
    game: Game[PositionT, MoveT],
    *,
    plies: tuple[int, int],
    seed: int,
    exclude: Iterable[Hashable] = (),
) -> Iterator[tuple[PositionT, tuple[MoveT, ...]] | None]:
    """초기 국면에서 `plies` 범위의 수만큼 무작위로 걸을 때마다, 닿은 국면과 그 수순을 끝없이 낸다.

    끝난 국면과 `board_key` 가 `exclude` 나 앞에 나온 것과 같은 국면은 `None` 이다.
    """
    rng = random.Random(seed)
    seen: set[Hashable] = set(exclude)
    while True:
        position = game.initial_position()
        moves: list[MoveT] = []
        for _ in range(rng.randint(*plies)):
            if game.outcome(position) is not None:
                break
            moves.append(rng.choice(game.legal_moves(position)))
            position = game.apply_move(position, moves[-1])
        key = game.board_key(position)
        if key in seen or game.outcome(position) is not None:
            yield None
        else:
            seen.add(key)
            yield position, tuple(moves)


def balanced_openings(
    game: Game[PositionT, MoveT],
    count: int,
    *,
    plies: tuple[int, int],
    depth: int,
    seed: int,
    exclude: Iterable[Hashable] = (),
) -> tuple[PositionT, ...]:
    """초기 국면에서 `plies` 범위의 수만큼 무작위로 두어 닿는, 서로 다른(`board_key`) 시작 판들.

    끝난 국면과 `depth` 수 안에 승패가 강제되는 국면은 버린다. `depth` 보다 깊은 곳에서 정해지는
    판은 남는다. `board_key` 가 `exclude` 에 있는 판도 버리고 다시 뽑는다 — 다른 묶음과 겹치지
    않게 한다. `count` 개를 찾지 못하면 `ValueError` 다.
    """
    found: list[PositionT] = []
    candidates = opening_candidates(game, plies=plies, seed=seed, exclude=exclude)
    for candidate in islice(candidates, count * _TRIES_PER_OPENING):
        if len(found) == count:
            break
        if candidate is not None and forced_result(game, candidate[0], depth) == 0:
            found.append(candidate[0])
    if len(found) < count:
        raise ValueError(f"시작 판 {count}개를 찾지 못했다 ({len(found)}개)")
    return tuple(found)
