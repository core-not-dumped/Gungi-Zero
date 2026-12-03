"""신경망의 자리. numpy → torch 변환, 배치, 디바이스는 여기서 맡는다."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import torch


class Network(Protocol):
    """정규형 입력 → 정책 로짓, 가치. 구현은 갈아끼울 수 있다.

    생성자는 게임의 `tensor_shape`·`action_space_size` 와 구조 설정만 받는다. 합법수 마스크는
    씌우지 않는다 — 부르는 쪽이 씌운다.
    """

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(B, C, H, W)` → 정책 로짓 `(B, A)`, 가치 `(B,)`.

        정책은 정규형 프레임의 행동 인덱스로 읽고, 가치는 `[-1, 1]` 이며 둘 차례인 쪽 시점이다.
        평가가 신경망의 상태를 바꾸면 안 된다 — BatchNorm 같은 층이 있으면 평가 모드로 넘긴다.
        """
        ...


@dataclass(frozen=True, slots=True)
class AuxiliaryHeads:
    """신경망에 있는 보조 머리 (`CONTEXT.md`). 학습할 때만 쓰고 대국과 채점은 보지 않는다."""

    soft_policy: bool = False
    opponent_policy: bool = False
    # 짧은 시야의 가치의 개수. 0 이면 머리가 없다.
    short_values: int = 0


class TrainingOutputs(NamedTuple):
    """학습할 때의 모든 머리의 출력. 없는 머리는 `None` 이다. 모두 정규형 프레임이다."""

    # 정책 로짓 `(B, A)` 와 가치 `(B,)`.
    policy: torch.Tensor
    value: torch.Tensor
    # 부드러운 정책의 로짓 `(B, A)`.
    soft_policy: torch.Tensor | None = None
    # 상대의 다음 수의 로짓 `(B, A)`. 지금 둘 차례인 쪽의 프레임이다.
    opponent_policy: torch.Tensor | None = None
    # 짧은 시야의 가치 `(B, 개수)`. 둘 차례인 쪽 시점이다.
    short_values: torch.Tensor | None = None


@runtime_checkable
class AuxiliaryNetwork(Protocol):
    """보조 머리가 있는 신경망."""

    auxiliary: AuxiliaryHeads

    def training_outputs(self, boards: torch.Tensor) -> TrainingOutputs: ...


def to_tensor(
    arrays: Sequence[npt.NDArray[Any] | np.generic], device: torch.device | str = "cpu"
) -> torch.Tensor:
    """모양이 같은 배열(또는 numpy 스칼라)들을 배치 축을 앞에 둔 텐서로. 자료형은 그대로다."""
    return torch.from_numpy(np.stack(arrays)).to(device)


def evaluate_batch(
    network: Network,
    boards: Sequence[npt.NDArray[np.float32]],
    device: torch.device | str = "cpu",
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """국면들의 `encode` 텐서를 한 번에 평가해 정책 로짓 `(B, A)` 와 가치 `(B,)` 를 돌려준다."""
    return evaluate_boards(network, np.stack(boards), device)


def evaluate_boards(
    network: Network, boards: npt.NDArray[np.float32], device: torch.device | str = "cpu"
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """`evaluate_batch` 와 같고, 이미 하나로 묶인 `(B, C, H, W)` 배열을 받는다."""
    with torch.inference_mode():
        logits, values = network(torch.from_numpy(boards).to(device))
    return logits.cpu().numpy(), values.cpu().numpy()


def evaluate(
    network: Network, board: npt.NDArray[np.float32], device: torch.device | str = "cpu"
) -> tuple[npt.NDArray[np.float32], float]:
    """국면 하나의 `encode` 텐서를 평가해 정책 로짓 `(A,)` 와 가치를 돌려준다."""
    logits, values = evaluate_batch(network, [board], device)
    return logits[0], float(values[0])
