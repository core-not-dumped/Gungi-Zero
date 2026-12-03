import time
from pathlib import Path
from scripts.shared.panel import CHEAP_OPPONENTS, PANEL_OPPONENTS, Panel, file_sha256, panel_scorer
from scripts.shared.setups import SETUPS
setup = SETUPS["middle-gungi"]
p = Path("checkpoints/middle-short-products/generation-0040.pt")
_, score = panel_scorer(setup, Panel(p, "gumbel", file_sha256(p)), simulations=setup.evaluation_simulations, device="cuda")
for names in (CHEAP_OPPONENTS, PANEL_OPPONENTS):
    t = time.time(); r = score(p, "gumbel", names); print(len(names), "opponents", f"{time.time()-t:.0f}s", r, flush=True)
