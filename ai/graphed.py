"""CUDA 에서 신경망 호출의 비용을 줄이는 평가기.

층마다 GPU 에 명령을 넣는 일을 한 번 기록해 두고(CUDA graph) 호출마다 재생한다. 기록은 묶음 크기가
고정이라 작은 묶음은 남는 자리를 둔 채 계산한다. 그래서 크기가 다른 기록을 여럿 두고, 들어온 판이
다 들어가는 가장 작은 것을 쓴다 (`docs/speedup.md` 의 6단계 티켓 04).
"""

from __future__ import annotations

import torch

from ai.network import Network

# 가장 작은 기록의 판 수. 이보다 작게 나눠도 빨라지지 않았다.
SMALLEST = 8


def recorded_sizes(size: int) -> tuple[int, ...]:
    """`size` 판까지 받을 때의 기록들: 8, 16, 32, … 와 `size`. 작은 것부터다."""
    sizes = []
    smaller = SMALLEST
    while smaller < size:
        sizes.append(smaller)
        smaller *= 2
    return (*sizes, size)


class _Recording:
    """`size` 판짜리 기록 하나."""

    def __init__(
        self,
        network: Network,
        tensor_shape: tuple[int, int, int],
        size: int,
        device: torch.device | str,
    ) -> None:
        self.size = size
        self._inputs = torch.zeros((size, *tensor_shape), device=device)
        with torch.no_grad():
            # 처음 몇 번의 준비 작업은 기록에 넣지 않는다.
            with torch.cuda.stream(torch.cuda.Stream(device=device)):
                for _ in range(3):
                    network(self._inputs)
            torch.cuda.synchronize(device)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._outputs = network(self._inputs)

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(boards)
        self._inputs[:count].copy_(boards)
        self._graph.replay()
        logits, values = self._outputs
        # 기록의 출력 자리는 다음 호출이 덮어쓴다.
        return logits[:count].clone(), values[:count].clone()


class GraphedNetwork:
    """`network` 를 `size` 판까지의 기록들로 감싼 `Network`. `size` 보다 큰 묶음은 `network` 가
    그대로 평가한다.

    평가 모드에서만 만든다. 기록은 가중치의 자리를 가리키므로, 학습한 뒤에는 새로 만들어 쓴다.
    """

    def __init__(
        self,
        network: Network,
        tensor_shape: tuple[int, int, int],
        size: int,
        device: torch.device | str,
    ) -> None:
        if getattr(network, "training", False):
            raise ValueError("평가 모드의 신경망만 기록한다")
        # 기록은 가중치를 붙들지 않는다. 기록이 있는 동안 신경망이 지워지지 않게 들고 있는다.
        self._network = network
        self._recordings = [
            _Recording(network, tensor_shape, recorded, device) for recorded in recorded_sizes(size)
        ]

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        count = len(boards)
        for recording in self._recordings:
            if count <= recording.size:
                return recording(boards)
        return self._network(boards)
