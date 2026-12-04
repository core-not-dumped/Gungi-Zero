"""병렬 채점의 프로세스 트리 전체 최대 메모리(RSS 합)와 GPU 메모리를 잰다.

usage: python measure_score_memory.py <시작 판 수> <workers>
"""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from scripts.shared.panel import PANEL_OPPONENTS, Panel, file_sha256, panel_scorer
from scripts.shared.setups import SETUPS

GRADED = next(Path("checkpoints/optuna").glob("middle-t001-*/generation-0019.pt"))
FIFTH = Path("checkpoints/middle-short-products/generation-0040.pt")


def gpu_used_mb() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    ).stdout
    return int(out.split()[0])


def main() -> None:
    openings, workers = int(sys.argv[1]), int(sys.argv[2])
    setup = SETUPS["middle-gungi"]
    _, score = panel_scorer(
        setup, Panel(FIFTH, "gumbel", file_sha256(FIFTH)),
        simulations=setup.evaluation_simulations, device="cuda", openings=openings, workers=workers,
        search_engine=os.environ.get("SEARCH_ENGINE", "python"),
    )
    me = psutil.Process()
    peak = {"rss": 0, "gpu": 0, "processes": 0}
    stop = threading.Event()
    gpu_before = gpu_used_mb()

    def sample() -> None:
        while not stop.is_set():
            tree = [me, *me.children(recursive=True)]
            rss = 0
            for p in tree:
                try:
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            peak["rss"] = max(peak["rss"], rss)
            peak["processes"] = max(peak["processes"], len(tree))
            peak["gpu"] = max(peak["gpu"], gpu_used_mb())
            time.sleep(1)

    thread = threading.Thread(target=sample)
    thread.start()
    started = time.time()
    points = score(GRADED, "gumbel", PANEL_OPPONENTS)
    seconds = time.time() - started
    stop.set()
    thread.join()
    print(
        {"engine": os.environ.get("SEARCH_ENGINE", "python"), "workers": workers, "openings": openings, "seconds": round(seconds),
         "peak_rss_gb": round(peak["rss"] / 2**30, 2), "peak_processes": peak["processes"],
         "gpu_before_mb": gpu_before, "gpu_peak_mb": peak["gpu"], "total": points["total"]},
        flush=True,
    )


if __name__ == "__main__":
    main()
