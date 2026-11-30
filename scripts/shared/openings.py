"""실력을 재는 대국의 시작 판을 게임에 맞춰 고른다.

풀이가 있는 게임(지금은 나노 군의)은 시험 판(ADR-0007), 그 밖의 게임은 몇 수 안에 승패가 정해지지
않는 판(`eval.openings`)이다.

미니 군의는 그 판을 두 묶음으로 나눈다 (ADR-0010). 완료를 판정하는 **시험 시작 판**(시드 0, 100개)과
하이퍼파라미터를 고르는 **연습 시작 판**(시드 1, 50개, 시험 시작 판과 `board_key` 가 같은 판은 다시
뽑는다)이다. 두 묶음의 지문은 고정값이라, 룰 엔진이나 뽑는 방법이 바뀌어 판이 달라지면 채점 전에
멈춘다. 그때는 ADR-0010 의 지문을 고치고 그 전의 점수와 비교하지 않는다.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from eval.openings import balanced_openings
from games.mini_gungi import Gungi
from scripts.shared.hyperparameters import OPENING_DEPTH, OPENING_PLIES, OPENING_SEED
from scripts.shared.setups import GameSetup
from scripts.shared.solution import SOLUTION_PATH, load_solution_of
from scripts.shared.trials import fingerprint, nano_trials

ItemT = TypeVar("ItemT")

# 풀이에서 시험 판을 뽑는 게임.
SOLVED_GAMES = ("nano-gungi",)

# 미니 군의의 시작 판에서 버리는 강제 승패의 깊이 (ADR-0010, ADR-0011).
MINI_OPENING_DEPTH = 5

# 시작 판 묶음의 이름. 첫 번째(시험 시작 판)가 기본이다.
TEST_OPENINGS = "test"
PRACTICE_OPENINGS = "practice"
OPENING_SETS = (TEST_OPENINGS, PRACTICE_OPENINGS)


@dataclass(frozen=True)
class OpeningSet:
    seed: int
    count: int
    # 묶음 전체의 sha256 (`_fingerprint`). ADR-0010 에 적혀 있다.
    fingerprint: str
    # 이 깊이 안에 승패가 강제되는 판은 버린다.
    depth: int = OPENING_DEPTH


# 두 묶음으로 나누는 게임과 그 묶음 (ADR-0010). 시험 시작 판의 시드는 그 전의 `OPENING_SEED` 다.
OPENING_SET_GAMES: dict[str, dict[str, OpeningSet]] = {
    # ADR-0011 의 배치(兵 3개). 이전 배치에서 5수 강제승이 시험 시작 판의 17% 라 깊이를 3 에서 5 로
    # 올렸다.
    "mini-gungi": {
        TEST_OPENINGS: OpeningSet(
            OPENING_SEED,
            100,
            "a6525e7a173b2ba6e91bcaa5078a687611714094fb79135defdfd0aafdd8f717",
            depth=MINI_OPENING_DEPTH,
        ),
        PRACTICE_OPENINGS: OpeningSet(
            1,
            50,
            "4986c9ff937bb7651a26ad92dbcbdf4020938c5c388da921b58b0267669d9d72",
            depth=MINI_OPENING_DEPTH,
        ),
    }
}
# 뽑은 묶음. 미니 군의의 시험 시작 판은 뽑는 데 십여 초가 걸린다.
_drawn: dict[tuple[str, str], tuple[Any, ...]] = {}


@dataclass(frozen=True)
class Openings:
    positions: list[Any]
    # `trial_positions` 나 `balanced`.
    source: str
    # 같은 시작 판인지 가르는 값.
    fingerprint: str


def spread(items: Sequence[ItemT], count: int) -> list[ItemT]:
    """처음부터 끝까지 고른 간격으로 `count` 개. 시험 판은 층끼리 이어져 있어 층의 비율이 남는다."""
    if not 1 <= count <= len(items):
        raise ValueError(f"1개에서 {len(items)}개까지 고를 수 있다: {count}")
    return [items[index * len(items) // count] for index in range(count)]


def _fingerprint(game: Any, positions: Sequence[Any]) -> str:
    text = "".join(game.render(position) for position in positions)
    return hashlib.sha256(text.encode()).hexdigest()


def _balanced(
    game: Any, count: int, seed: int, exclude: Sequence[Any] = (), depth: int = OPENING_DEPTH
) -> tuple[Any, ...]:
    keys = [game.board_key(position) for position in exclude]
    return balanced_openings(game, count, plies=OPENING_PLIES, depth=depth, seed=seed, exclude=keys)


def opening_set(setup: GameSetup, name: str) -> tuple[Any, ...]:
    """두 묶음으로 나누는 게임의 묶음 `name` 전체. 지문이 고정값과 다르면 `ValueError` 다."""
    sets = OPENING_SET_GAMES.get(setup.name)
    if sets is None:
        raise ValueError(f"{setup.name} 에는 시작 판 묶음이 없다")
    if name not in sets:
        raise ValueError(f"모르는 시작 판 묶음이다: {name!r} (고를 수 있는 것: {OPENING_SETS})")
    if (setup.name, name) not in _drawn:
        game = setup.game
        wanted = sets[name]
        # 연습 시작 판은 시험 시작 판과 겹치지 않게 뽑는다.
        exclude = () if name == TEST_OPENINGS else opening_set(setup, TEST_OPENINGS)
        positions = _balanced(game, wanted.count, wanted.seed, exclude, wanted.depth)
        found = _fingerprint(game, positions)
        if found != wanted.fingerprint:
            raise ValueError(
                f"{setup.name} 의 {name} 시작 판 지문이 ADR-0010 의 값과 다르다 "
                f"({found[:8]}…, 기대 {wanted.fingerprint[:8]}…). 룰 엔진이나 뽑는 방법이 바뀌었다"
            )
        _drawn[setup.name, name] = positions
    return _drawn[setup.name, name]


def openings_for(
    setup: GameSetup,
    count: int,
    solution: Path = SOLUTION_PATH,
    *,
    opening_set_name: str = TEST_OPENINGS,
) -> Openings:
    """`setup` 의 게임에서 실력을 재는 시작 판 `count` 개. 고를 수 없으면 `ValueError`, 풀이가
    필요한데 읽지 못하면 `OSError` 나 `ValueError` 다.

    두 묶음으로 나누는 게임(미니 군의)은 묶음 `opening_set_name` 의 앞 `count` 개다. 시험 시작 판의
    앞 `count` 개는 그 전에 같은 `count` 로 뽑던 판과 같다(같은 시드로 같은 순서로 찾는다). 그 밖의
    게임에는 묶음이 하나뿐이라 연습 시작 판을 고르면 `ValueError` 다.
    """
    game = setup.game
    if setup.name in OPENING_SET_GAMES:
        positions = opening_set(setup, opening_set_name)
        if not 1 <= count <= len(positions):
            raise ValueError(f"시작 판은 1개에서 {len(positions)}개까지 고를 수 있다: {count}")
        chosen = list(positions[:count])
        return Openings(chosen, f"{opening_set_name}_openings", _fingerprint(game, chosen))
    if opening_set_name != TEST_OPENINGS:
        raise ValueError(f"{setup.name} 에는 연습 시작 판이 없다")
    if setup.name in SOLVED_GAMES:
        trials = spread(nano_trials(load_solution_of(setup, solution)), count)
        assert isinstance(game, Gungi)
        return Openings(
            [trial.position for trial in trials], "trial_positions", fingerprint(game, trials)
        )
    positions = _balanced(game, count, OPENING_SEED)
    return Openings(list(positions), "balanced", _fingerprint(game, positions))
