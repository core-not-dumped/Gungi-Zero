"""미들 10x128 신경망 호출 하나의 시간을 정밀도·메모리 배치·판 수별로 잰다 (티켓 01-①).

uv run python .scratch/training-speed/runs/measure_precision.py [체크포인트]

지금의 자가 대국과 같이 CUDA graph 로 기록해 재생한다. 입력은 무작위로 둔 실제 국면이다.
출력 차이는 같은 입력의 fp32(TF32 끔) 대비 정책 확률·가치의 최대 차이다.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ai.checkpoint import load_network
from scripts.shared.setups import SETUPS

CHECKPOINT = Path(sys.argv[1] if len(sys.argv) > 1 else "checkpoints/middle-short-products/generation-0040.pt")
SIZES = (8, 16, 32, 64)
REPLAYS = 300


def positions(game, count: int, seed: int = 0):
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        position = game.initial_position()
        for _ in range(rng.randrange(0, 40)):
            if game.outcome(position) is not None:
                break
            position = game.apply_move(position, rng.choice(game.legal_moves(position)))
        if game.outcome(position) is None:
            boards.append(game.encode(position))
    return np.stack(boards)


class Recorded:
    def __init__(self, network, inputs, dtype, channels_last):
        self.inputs = inputs.clone()
        if channels_last:
            self.inputs = self.inputs.contiguous(memory_format=torch.channels_last)
        self.dtype = dtype

        def run():
            if dtype is None:
                return network(self.inputs)
            with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                logits, values = network(self.inputs)
            return logits.float(), values.float()

        with torch.no_grad():
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.outputs = run()

    def time(self) -> float:
        for _ in range(20):
            self.graph.replay()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(REPLAYS):
            self.graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - start) / REPLAYS * 1e6


def main() -> None:
    setup = SETUPS["middle-gungi"]
    game = setup.game
    boards = torch.from_numpy(positions(game, 256)).cuda()
    rows = []
    reference = {}
    configs = [
        ("fp32-tf32", None, False, True),
        ("fp32", None, False, False),
        ("bf16", torch.bfloat16, False, True),
        ("bf16-cl", torch.bfloat16, True, True),
        ("fp16", torch.float16, False, True),
        ("fp16-cl", torch.float16, True, True),
    ]
    for name, dtype, channels_last, tf32 in configs:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        network = load_network(game, CHECKPOINT).cuda().eval()
        if channels_last:
            network = network.to(memory_format=torch.channels_last)
        for size in SIZES:
            recorded = Recorded(network, boards[:size], dtype, channels_last)
            micros = min(recorded.time() for _ in range(3))
            # 출력 차이: 256판을 크기씩 나눠 평가한다.
            policies, values = [], []
            for start in range(0, len(boards), size):
                recorded.inputs.copy_(boards[start : start + size])
                recorded.graph.replay()
                logits, value = recorded.outputs
                policies.append(torch.softmax(logits.float(), dim=1).clone())
                values.append(value.float().clone())
            policy = torch.cat(policies)
            value = torch.cat(values)
            finite = bool(torch.isfinite(policy).all() and torch.isfinite(value).all())
            if name == "fp32":
                reference[size] = (policy, value)
            rows.append(dict(precision=name, size=size, micros=round(micros, 1), finite=finite,
                             _policy=policy, _value=value))
            del recorded
    torch.backends.cudnn.allow_tf32 = True
    for row in rows:
        ref_policy, ref_value = reference[row["size"]]
        row["policy_diff"] = float((row.pop("_policy") - ref_policy).abs().max())
        row["value_diff"] = float((row.pop("_value") - ref_value).abs().max())
        print(json.dumps(row, ensure_ascii=False))
    print()
    print(f"{'정밀도':<10}" + "".join(f"{s:>9}판" for s in SIZES) + "   정책차이   가치차이")
    for name, *_ in configs:
        mine = [r for r in rows if r["precision"] == name]
        print(f"{name:<10}" + "".join(f"{r['micros']:>9.0f}µs" for r in mine)
              + f"   {max(r['policy_diff'] for r in mine):.1e}   {max(r['value_diff'] for r in mine):.1e}"
              + ("" if all(r["finite"] for r in mine) else "  NaN/inf!"))


if __name__ == "__main__":
    main()
