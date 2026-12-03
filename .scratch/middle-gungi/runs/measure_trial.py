"""시도 하나의 세대 시간과 프로세스 트리 메모리를 잰다. 인자: 판 탐색 작업자 세대.
uv run --with psutil python .scratch/middle-gungi/runs/measure_trial.py 300 300 2 3"""
import subprocess, sys, time
import psutil

episodes, sims, workers, gens = sys.argv[1:5]
cmd = ["uv", "run", "python", "-m", "scripts.train", "--game", "middle-gungi", "--method", "gumbel",
       "--generations", gens, "--device", "cuda", "--self-play-engine", "rust", "--seed", "0",
       "--episodes-per-generation", episodes, "--simulations", sims, "--self-play-workers", workers,
       "--wandb", "disabled", "--checkpoint-dir", f"checkpoints/middle-measure-{episodes}-{sims}-{workers}"]
start = time.time()
proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
root = psutil.Process(proc.pid)
peak = 0
while proc.poll() is None:
    try:
        total = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
        peak = max(peak, total)
    except psutil.Error:
        pass
    time.sleep(1)
secs = time.time() - start
print(f"episodes={episodes} sims={sims} workers={workers} gens={gens} total={secs:.0f}s per_gen={secs/int(gens):.0f}s peak_rss={peak/2**30:.1f}GB")
