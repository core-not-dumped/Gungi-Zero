#!/bin/bash
# 티켓 04: 정책 출력 모양 비교용 짧은 학습 (같은 계산량, 시드 0). 패널의 다섯 번째 상대도 여기서 고른다.
cd "$(dirname "$0")/../../.."
for head in planes products; do
  uv run python -m scripts.train --game middle-gungi --method gumbel --generations 40 \
    --device cuda --self-play-engine rust --policy-head $head --seed 0 \
    --checkpoint-dir checkpoints/middle-short-$head --wandb online --wandb-name "middle short $head" \
    > .scratch/middle-gungi/runs/short-$head.log 2>&1
done
