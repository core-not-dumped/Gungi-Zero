"""탐색 AI 한 수의 시간: Python 대 Rust (미들 군의, 한 판의 국면들).

usage: python measure_alphabeta_engines.py [국면 수]
"""
import sys
import time

from scripts.shared.players import search_player
from scripts.shared.setups import SETUPS
from tests.test_position_cost import random_walk


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    setup = SETUPS["middle-gungi"]
    walk = [p for p in random_walk(setup.game, 0) if setup.game.outcome(p) is None]
    positions = walk[:: max(1, len(walk) // count)][:count]
    for depth in (1, 2, 3):
        row = {"depth": depth, "positions": len(positions)}
        chosen = {}
        for engine in ("python", "rust"):
            ai = search_player(setup, depth, seed=0, engine=engine)
            started = time.perf_counter()
            chosen[engine] = [ai.choose(p) for p in positions]
            row[engine + "_ms_per_move"] = round((time.perf_counter() - started) * 1000 / len(positions), 2)
        row["same_moves"] = chosen["python"] == chosen["rust"]
        row["speedup"] = round(row["python_ms_per_move"] / row["rust_ms_per_move"], 1)
        print(row, flush=True)


if __name__ == "__main__":
    main()
