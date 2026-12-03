import sys
import time
from pathlib import Path

from scripts.shared.panel import PANEL_OPPONENTS, Panel, file_sha256, panel_scorer
from scripts.shared.setups import SETUPS

openings = int(sys.argv[1])
setup = SETUPS["middle-gungi"]
p = Path("checkpoints/middle-short-products/generation-0040.pt")
_, score = panel_scorer(
    setup, Panel(p, "gumbel", file_sha256(p)),
    simulations=setup.evaluation_simulations, device="cuda", openings=openings,
)
for name in PANEL_OPPONENTS:
    t = time.time()
    r = score(p, "gumbel", (name,))
    print(name, f"{time.time() - t:.0f}s", r, flush=True)
