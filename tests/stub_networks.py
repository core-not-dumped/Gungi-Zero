"""신경망 자리에 꽂는 시험용 신경망과 시험용 자료."""

from typing import Any

import torch


class Everything(frozenset[Any]):
    """무엇이든 들어 있는 집합."""

    def __contains__(self, key: object) -> bool:
        return True


class UniformNetwork:
    """균등 정책, 가치 0. 맞는 수는 탐색이 종료 국면을 정확히 평가하는 데에서만 나온다."""

    def __init__(self, tensor_shape: tuple[int, int, int], action_space_size: int) -> None:
        self._tensor_shape = tensor_shape
        self._action_space_size = action_space_size
        # 몇 번 평가했는지. 탐색이 신경망을 부르지 않아야 하는 곳을 시험한다.
        self.calls = 0

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert boards.shape[1:] == self._tensor_shape
        self.calls += 1
        batch = boards.shape[0]
        return torch.zeros(batch, self._action_space_size), torch.zeros(batch)


class PerBoardModule(torch.nn.Module):
    """판마다 따로 정해지는 출력에 학습하는 정책 로짓을 더한다.

    묶는 크기, 장치 안의 스레드 수와 상관없이 같은 판·같은 가중치에는 정확히 같은 답이다. 그래서
    작업자 수를 바꿔도 같은 대국이 나와야 하는 곳을 시험한다. 작업자 프로세스가 import 할 수 있게
    모듈의 맨 위에 둔다.
    """

    ramp: torch.Tensor

    def __init__(self, action_space_size: int) -> None:
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(action_space_size))
        self.register_buffer("ramp", (torch.arange(action_space_size) % 7).float())

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        weights = (torch.arange(boards[0].numel()) % 11).float()
        mark = (boards.flatten(1) * weights).sum(dim=1)
        fixed = (mark[:, None] + self.ramp) % 5
        values = ((mark % 9) - 4) / 8 + self.logits.sum() * 0
        return fixed + self.logits, values


class FailingModule(torch.nn.Module):
    """평가하면 예외를 낸다. `exit_code` 를 주면 예외 대신 프로세스를 그 코드로 끝낸다."""

    def __init__(self, exit_code: int | None = None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self._exit_code = exit_code

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._exit_code is not None:
            import os

            os._exit(self._exit_code)
        raise ValueError("일부러 낸 예외")
