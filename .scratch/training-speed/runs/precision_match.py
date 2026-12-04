"""같은 체크포인트를 fp32 와 낮은 정밀도로 두게 해 (1) 같은 국면에서 고르는 수가 얼마나 같은지,
(2) 연습 시작 판에서 맞붙인 승패를 잰다 (티켓 02 의 값싼 확인).

uv run python .scratch/training-speed/runs/precision_match.py [체크포인트] [bf16|fp16]
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import torch

from ai.batched import EvaluationCache
from ai.checkpoint import load_network
from ai.graphed import GraphedNetwork
from ai.mcts import MCTSAI
from eval.opening_match import play_openings_together
from scripts.shared.hyperparameters import MIDDLE_GUNGI_EVALUATION_SIMULATIONS
from scripts.shared.openings import PRACTICE_OPENINGS, TEST_OPENINGS, opening_set
from scripts.shared.players import evaluation_search
from scripts.shared.setups import SETUPS

CHECKPOINT = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/middle-short-products/generation-0040.pt")
DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}[sys.argv[2] if len(sys.argv) > 2 else "bf16"]
SIMULATIONS = MIDDLE_GUNGI_EVALUATION_SIMULATIONS
DEVICE = "cuda"


class Low:
    def __init__(self, network):
        self._network = network
        self.training = False

    def __call__(self, boards):
        boards = boards.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=DTYPE, cache_enabled=False):
            logits, values = self._network(boards)
        return logits.float(), values.float()


def main() -> None:
    setup = SETUPS["middle-gungi"]
    game = setup.game
    full = load_network(game, CHECKPOINT).to(DEVICE).eval()
    low_net = load_network(game, CHECKPOINT).to(DEVICE).eval().to(memory_format=torch.channels_last)
    low = Low(low_net)

    # (1) 같은 국면에서 고르는 수. 시험·연습 시작 판 150개.
    positions = list(opening_set(setup, TEST_OPENINGS)) + list(opening_set(setup, PRACTICE_OPENINGS))
    full_search = evaluation_search(game, full, simulations=SIMULATIONS, method="gumbel", device=DEVICE)
    low_search = evaluation_search(game, low, simulations=SIMULATIONS, method="gumbel", device=DEVICE)
    same = 0
    value_gap = []
    with torch.inference_mode():
        for position in positions:
            a, b = full_search.search(position), low_search.search(position)
            same += a.select_move(0.0, random.Random(0)) == b.select_move(0.0, random.Random(0))
            value_gap.append(abs(a.value - b.value))
    print(json.dumps({"positions": len(positions), "same_move": same,
                      "mean_root_value_gap": sum(value_gap) / len(value_gap),
                      "max_root_value_gap": max(value_gap)}), flush=True)

    # (2) 연습 시작 판 50개 × 선후 = 100판. player 는 낮은 정밀도, 상대는 같은 체크포인트의 fp32.
    openings = opening_set(setup, PRACTICE_OPENINGS)
    parallel = 64
    evaluator = GraphedNetwork(low, game.tensor_shape, parallel, DEVICE)
    player_search = evaluation_search(game, evaluator, simulations=SIMULATIONS, method="gumbel", device=DEVICE)

    def opponent(index: int):
        search = evaluation_search(game, full, simulations=SIMULATIONS, method="gumbel", device=DEVICE)
        return MCTSAI(search, temperature=0.0, seed=index)

    start = time.perf_counter()
    score = play_openings_together(
        game, openings, ("low", player_search), ("fp32", opponent),
        network=evaluator, parallel=parallel, device=DEVICE, cache=EvaluationCache(10000),
    )
    games = score.wins + score.draws + score.losses
    points = (score.wins + 0.5 * score.draws) / games
    clipped = min(max(points, 1e-3), 1 - 1e-3)
    elo = -400 * math.log10(1 / clipped - 1)
    print(json.dumps({"wins": score.wins, "draws": score.draws, "losses": score.losses,
                      "score": points, "elo_low_minus_fp32": round(elo, 1),
                      "seconds": round(time.perf_counter() - start)}), flush=True)


if __name__ == "__main__":
    main()
