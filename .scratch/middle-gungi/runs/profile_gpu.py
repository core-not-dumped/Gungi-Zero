"""미들 군의 학습 스텝의 GPU 프로파일.

학습 스텝(`ai.training.train_steps`)이 어디에 시간을 쓰는지 잰다. 샘플은 무작위 대국의 국면에서
만든 모양이 같은 가짜 데이터다(정책은 합법수 위의 무작위 분포). 시간 값은 같은 신경망·같은 배치
크기에서 의미가 있다.

usage: python profile_gpu.py [스텝 수]
"""

import random
import sys
import time
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import torch

from ai.losses import _legal_cross_entropy, _outputs, _spread, _value_target
from ai.network import to_tensor
from ai.resnet import ResNet
from ai.self_play import SparsePolicy, TrainingSample
from ai.training import train_steps
from scripts.shared.setups import SETUPS
from tests.test_position_cost import random_walk

DEVICE = "cuda"


def make_samples(setup, count: int) -> list[TrainingSample]:
    game = setup.game
    rng = np.random.default_rng(0)
    samples: list[TrainingSample] = []
    seed = 0
    while len(samples) < count:
        for position in random_walk(game, seed):
            moves = game.legal_moves(position)
            if not moves:
                continue
            indices = np.array(sorted({game.action_index(move) for move in moves}), dtype=np.int32)
            weights = rng.random(len(indices)).astype(np.float32)
            policy = SparsePolicy(indices, weights / weights.sum())
            value = float(rng.choice([-1.0, 0.0, 1.0]))
            samples.append(TrainingSample(game.encode(position), policy, value))
        seed += 1
    return samples[:count]


def sync() -> None:
    torch.cuda.synchronize()


def timed(function: Callable[[], object]) -> tuple[object, float]:
    sync()
    started = time.perf_counter()
    result = function()
    sync()
    return result, (time.perf_counter() - started) * 1000


def one_step(network, optimizer, samples, config, rng, *, autocast: bool, channels_last: bool,
             parts: dict[str, float] | None = None) -> None:
    """`train_steps` 의 한 스텝을 단계마다 동기화해 잰다. `parts` 가 있으면 단계별 ms 를 더한다."""

    def stage(name: str, function):
        if parts is None:
            return function()
        result, ms = timed(function)
        parts[name] = parts.get(name, 0.0) + ms
        return result

    batch = stage("1 샘플 뽑기(파이썬)", lambda: rng.choices(samples, k=config.batch_size))

    def build():
        boards = to_tensor([sample.board for sample in batch], DEVICE)
        values = to_tensor(
            [np.float32(_value_target(sample, config.value_mix)) for sample in batch], DEVICE
        )
        if channels_last:
            boards = boards.contiguous(memory_format=torch.channels_last)
        return boards, values

    boards, values = stage("2 배치를 텐서로(복사 포함)", build)

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            return _outputs(network, boards, config.auxiliary_heads)

    outputs = stage("3 앞으로 계산(forward)", forward)

    def losses():
        masks, policies = _spread([sample.policy for sample in batch], outputs.policy)
        policy_loss = _legal_cross_entropy(outputs.policy.float(), masks, policies)
        value_loss = torch.nn.functional.mse_loss(outputs.value.float(), values)
        return policy_loss + value_loss

    total = stage("4 손실(마스크 펼치기 포함)", losses)
    optimizer.zero_grad()
    stage("5 뒤로 계산(backward)", total.backward)
    stage("6 optimizer.step", optimizer.step)
    stage("7 손실을 CPU 로(.item 동기화)", lambda: float(total.item()))


def fresh(setup):
    network = ResNet(
        setup.game.tensor_shape, setup.game.action_space_size, setup.network,
        setup.training.auxiliary_heads,
    ).to(DEVICE)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=setup.training.learning_rate,
        weight_decay=setup.training.weight_decay,
    )
    return network, optimizer


def run_variant(setup, samples, steps: int, *, autocast: bool, channels_last: bool, tf32: bool) -> float:
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = True
    network, optimizer = fresh(setup)
    if channels_last:
        network = network.to(memory_format=torch.channels_last)
    network.train()
    rng = random.Random(0)
    for _ in range(10):
        one_step(network, optimizer, samples, setup.training, rng, autocast=autocast, channels_last=channels_last)
    sync()
    started = time.perf_counter()
    for _ in range(steps):
        one_step(network, optimizer, samples, setup.training, rng, autocast=autocast, channels_last=channels_last)
    sync()
    return (time.perf_counter() - started) * 1000 / steps


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    setup = SETUPS["middle-gungi"]
    print("GPU:", torch.cuda.get_device_name(), "| 신경망:", setup.network, "| 배치:", setup.training.batch_size)
    samples = make_samples(setup, 20_000)

    # 1. 지금 코드 그대로 (train_steps)
    network, optimizer = fresh(setup)
    rng = random.Random(0)
    config = replace(setup.training, steps_per_generation=10)
    train_steps(network, optimizer, samples, config, rng, DEVICE)
    config = replace(setup.training, steps_per_generation=steps)
    sync()
    started = time.perf_counter()
    train_steps(network, optimizer, samples, config, rng, DEVICE)
    sync()
    print(f"\n[1] 지금 코드(train_steps): 스텝당 {(time.perf_counter() - started) * 1000 / steps:.1f} ms")

    # 2. 단계별 분해 (단계마다 동기화하므로 합이 조금 더 크다)
    network, optimizer = fresh(setup)
    network.train()
    rng = random.Random(0)
    for _ in range(10):
        one_step(network, optimizer, samples, setup.training, rng, autocast=False, channels_last=False)
    parts: dict[str, float] = {}
    for _ in range(steps):
        one_step(network, optimizer, samples, setup.training, rng, autocast=False, channels_last=False, parts=parts)
    total = sum(parts.values())
    print(f"\n[2] 단계별 (스텝당 ms, 합 {total / steps:.1f})")
    for name, ms in sorted(parts.items()):
        print(f"    {name:<28} {ms / steps:7.2f} ms  {100 * ms / total:5.1f}%")

    # 3. GPU 가 실제로 일한 시간 (torch.profiler)
    from torch.profiler import ProfilerActivity, profile

    network, optimizer = fresh(setup)
    network.train()
    rng = random.Random(0)
    for _ in range(10):
        one_step(network, optimizer, samples, setup.training, rng, autocast=False, channels_last=False)
    sync()
    started = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            one_step(network, optimizer, samples, setup.training, rng, autocast=False, channels_last=False)
        sync()
    wall = (time.perf_counter() - started) * 1000
    events = prof.key_averages()
    gpu_ms = sum(e.self_device_time_total for e in events) / 1000
    print(f"\n[3] 20스텝: 실제 시간 {wall:.0f} ms (프로파일러 부담 포함), GPU 커널 시간 합 {gpu_ms:.0f} ms"
          f" → GPU 가 일한 비율 약 {100 * gpu_ms / wall:.0f}%")
    print("    GPU 시간이 큰 연산 상위:")
    for e in sorted(events, key=lambda e: -e.self_device_time_total)[:10]:
        print(f"    {e.self_device_time_total / 1000 / 20:7.2f} ms/스텝  {e.count // 20:4d}회/스텝  {e.key[:70]}")

    # 4. 가정: 수치 설정을 바꾸면 스텝이 얼마나 빨라지나 (결과가 바뀌는 설정은 참고 값이다)
    print("\n[4] 설정별 스텝당 ms (같은 단계 코드, 동기화 없음)")
    base = None
    for label, options in (
        ("fp32 (지금)", {}),
        ("TF32 행렬곱", {"tf32": True}),
        ("channels_last", {"channels_last": True}),
        ("bf16 autocast", {"autocast": True}),
        ("bf16 + channels_last", {"autocast": True, "channels_last": True}),
    ):
        ms = run_variant(
            setup, samples, steps,
            autocast=options.get("autocast", False), channels_last=options.get("channels_last", False),
            tf32=options.get("tf32", False),
        )
        base = base or ms
        print(f"    {label:<24} {ms:7.1f} ms   {base / ms:4.2f}배")
    print("\n최대 GPU 메모리 할당:", round(torch.cuda.max_memory_allocated() / 2**20), "MiB")


if __name__ == "__main__":
    main()
