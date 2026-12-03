"""두 정책 머리의 40세대를 연습 시작 판 50개에서 랜덤 AI·탐색 AI 깊이 1·2·3 과 두어 채점한다
(ADR-0013 7절). 실행: uv run python .scratch/middle-gungi/runs/score_heads.py"""
import json
from pathlib import Path

from scripts.shared.panel import CHEAP_OPPONENTS, Panel, file_sha256, panel_scorer
from scripts.shared.setups import SETUPS

setup = SETUPS["middle-gungi"]
dummy = Path("checkpoints/middle-short-planes/generation-0040.pt")  # 쓰지 않는 다섯 번째 상대
_, score = panel_scorer(
    setup, Panel(dummy, "gumbel", file_sha256(dummy)),
    simulations=setup.evaluation_simulations, device="cuda",
)
result = {}
for head in ("planes", "products"):
    path = Path(f"checkpoints/middle-short-{head}/generation-0040.pt")
    result[head] = score(path, "gumbel", CHEAP_OPPONENTS)
    print(head, json.dumps(result[head]), flush=True)
Path(".scratch/middle-gungi/runs/heads-score.json").write_text(json.dumps(result, indent=1))
