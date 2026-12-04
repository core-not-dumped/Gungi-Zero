"""채점을 한 프로세스(workers=1)와 여러 프로세스로 돌려 시간과 승점을 견준다.

usage: python measure_score_workers.py <시작 판 수> <workers>...   (예: 10 3 1 3)
채점 대상은 Optuna 시도 1의 마지막 세대, 다섯 번째 상대는 패널의 짧은 학습 40세대다.
"""
import json
import sys
import time
from pathlib import Path

import psutil

from scripts.shared.panel import PANEL_OPPONENTS, Panel, file_sha256, panel_scorer
from scripts.shared.setups import SETUPS

GRADED = next(Path("checkpoints/optuna").glob("middle-t001-*/generation-0019.pt"))
FIFTH = Path("checkpoints/middle-short-products/generation-0040.pt")


def main() -> None:
    openings = int(sys.argv[1])
    setup = SETUPS["middle-gungi"]
    for workers in map(int, sys.argv[2:]):
        _, score = panel_scorer(
            setup,
            Panel(FIFTH, "gumbel", file_sha256(FIFTH)),
            simulations=setup.evaluation_simulations,
            device="cuda",
            openings=openings,
            workers=workers,
        )
        psutil.cpu_percent(interval=None)
        started = time.time()
        points = score(GRADED, "gumbel", PANEL_OPPONENTS)
        seconds = time.time() - started
        print(
            json.dumps(
                {
                    "workers": workers,
                    "openings": openings,
                    "seconds": round(seconds),
                    "cpu_percent": psutil.cpu_percent(interval=None),
                    "points": points,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
