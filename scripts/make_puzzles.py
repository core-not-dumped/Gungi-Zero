"""나노 군의의 풀이에서 묘수풀이를 뽑아 `puzzles/<게임>.json` 에 저장한다.

uv run python -m scripts.make_puzzles

도달 가능한 상태를 모두 돌아 몇 분 걸린다. 룰 엔진이나 풀이를 바꾸면 다시 만든다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from scripts.shared.puzzles import (
    PUZZLES_PER_TIER,
    PuzzleSet,
    find_puzzles,
    puzzles_path,
    save_puzzles,
)
from scripts.shared.setups import SETUPS
from scripts.shared.solution import SOLUTION_PATH, load_solution_of


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="묘수풀이를 뽑는다")
    parser.add_argument("--solution", type=Path, default=SOLUTION_PATH)
    parser.add_argument("--per-tier", type=int, default=PUZZLES_PER_TIER)
    parser.add_argument("--output", type=Path, help="기본은 puzzles/nano-gungi.json")
    args = parser.parse_args(argv)
    if args.per_tier < 1:
        parser.error("--per-tier 는 1 이상이다")
    setup = SETUPS["nano-gungi"]
    try:
        solution = load_solution_of(setup, args.solution)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("묘수풀이를 찾는다", file=sys.stderr, flush=True)
    puzzles = find_puzzles(solution, per_tier=args.per_tier)
    output = args.output or puzzles_path(setup.name)
    save_puzzles(PuzzleSet(setup.name, tuple(puzzles)), output)
    counts = Counter(puzzle.tier for puzzle in puzzles)
    print(json.dumps({"output": str(output), "counts": counts}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
