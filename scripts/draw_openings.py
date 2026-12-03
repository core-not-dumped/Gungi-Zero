"""저장해 두고 쓰는 시작 판(`OpeningSet.stored`, 지금은 미들 군의)을 뽑아 수순을 파일에 쓴다.

uv run python -m scripts.draw_openings --game middle-gungi --workers 8

뽑는 법은 쓸 때 뽑는 게임과 같다(`eval.openings.balanced_openings`). 강제 승패 검사만 프로세스에
나눈다. 묶음마다 지문을 찍으므로 `scripts.shared.openings.OPENING_SET_GAMES` 와 ADR 에 옮긴다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any

from eval.openings import forced_result, opening_candidates
from scripts.shared.hyperparameters import OPENING_PLIES
from scripts.shared.openings import (
    OPENING_SET_GAMES,
    OPENING_SETS,
    OpeningSet,
    openings_fingerprint,
)
from scripts.shared.setups import SETUPS

GAMES = tuple(
    name
    for name, sets in OPENING_SET_GAMES.items()
    if all(wanted.stored is not None for wanted in sets.values())
)
# 작업자 하나에 앞서 맡겨 두는 검사의 수.
AHEAD = 16


def _is_open(game_name: str, position: Any, depth: int) -> bool:
    game = SETUPS[game_name].game
    # 얕은 깊이에서 정해진 승패는 깊은 깊이에서도 그대로라, 싼 것부터 보아 빨리 버린다.
    return all(forced_result(game, position, shallow) == 0 for shallow in range(1, depth + 1))


def draw(
    game_name: str, wanted: OpeningSet, exclude: Sequence[Any], workers: int
) -> tuple[list[tuple[Any, tuple[Any, ...]]], int]:
    """묶음 하나의 (국면, 수순)과, 강제 승패로 버린 판의 수."""
    game = SETUPS[game_name].game
    candidates = (
        candidate
        for candidate in opening_candidates(
            game,
            plies=OPENING_PLIES,
            seed=wanted.seed,
            exclude=[game.board_key(position) for position in exclude],
        )
        if candidate is not None
    )
    found: list[tuple[Any, tuple[Any, ...]]] = []
    decided = 0
    waiting: deque[tuple[Any, Future[bool]]] = deque()
    with ProcessPoolExecutor(workers) as pool:
        while len(found) < wanted.count:
            # 앞에서부터 차례로 받아들여, 검사가 끝나는 순서가 결과를 바꾸지 않는다.
            while len(waiting) < workers * AHEAD:
                candidate = next(candidates)
                checking = pool.submit(_is_open, game_name, candidate[0], wanted.depth)
                waiting.append((candidate, checking))
            candidate, checked = waiting.popleft()
            if checked.result():
                found.append(candidate)
            else:
                decided += 1
        pool.shutdown(cancel_futures=True)
    return found, decided


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="저장해 두는 시작 판을 뽑는다")
    parser.add_argument("--game", choices=GAMES, default=GAMES[0])
    parser.add_argument("--workers", type=int, default=1, help="강제 승패를 검사하는 프로세스 수")
    parser.add_argument("--output", type=Path, help="기본은 그 게임이 읽는 파일")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers 는 1 이상이다")

    sets = OPENING_SET_GAMES[args.game]
    game: Any = SETUPS[args.game].game
    stored: dict[str, list[list[str]]] = {}
    exclude: list[Any] = []
    for name in OPENING_SETS:
        started = time.perf_counter()
        found, decided = draw(args.game, sets[name], exclude, args.workers)
        positions = [position for position, _ in found]
        # 연습 시작 판은 시험 시작 판과 겹치지 않게 뽑는다.
        exclude += positions
        stored[name] = [[game.render_move(move) for move in moves] for _, moves in found]
        record = {
            "set": name,
            "count": len(found),
            "depth": sets[name].depth,
            "decided": decided,
            "fingerprint": openings_fingerprint(game, positions),
            "seconds": round(time.perf_counter() - started, 1),
        }
        print(json.dumps(record), flush=True)

    output = args.output or sets[OPENING_SETS[0]].stored
    assert output is not None
    lines = ",\n".join(
        f'  "{name}": [\n'
        + ",\n".join(f"    {json.dumps(moves, ensure_ascii=False)}" for moves in openings)
        + "\n  ]"
        for name, openings in stored.items()
    )
    output.write_text("{\n" + lines + "\n}\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
