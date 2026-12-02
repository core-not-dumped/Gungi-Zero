"""작은 ResNet. `ai.network.Network` 프로토콜의 구현이다."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from ai.network import AuxiliaryHeads, TrainingOutputs

# 머리의 1x1 합성곱이 남기는 평면 수. 게임마다 바꾸지 않는다. 정책 머리는 칸마다 남긴 값으로
# 행동 공간(군의는 칸 수의 제곱의 두 배) 전체를 만들어야 해서 가치 머리보다 두껍다.
POLICY_PLANES = 32
VALUE_PLANES = 8


@dataclass(frozen=True, slots=True)
class ResNetConfig:
    """게임마다 다른 구조 설정."""

    blocks: int
    channels: int

    def __post_init__(self) -> None:
        if self.blocks < 1 or self.channels < 1:
            raise ValueError(f"블록 수와 채널 수는 1 이상이다: {self}")

    @classmethod
    def of_weights(cls, state: Mapping[str, torch.Tensor]) -> ResNetConfig:
        """`ResNet` 의 `state_dict` 에서 읽은 구조. 키 이름은 아래 `ResNet` 의 모양을 따른다."""
        return cls(
            blocks=sum(name.endswith(".first.0.weight") for name in state),
            channels=state["body.0.0.weight"].shape[0],
        )


def _convolution(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    """판 크기를 지키는 합성곱과 BatchNorm."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
    )


def _policy_head(channels: int, squares: int, action_space_size: int) -> nn.Sequential:
    return nn.Sequential(
        _convolution(channels, POLICY_PLANES, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(POLICY_PLANES * squares, action_space_size),
    )


def _value_head(channels: int, squares: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        _convolution(channels, VALUE_PLANES, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(VALUE_PLANES * squares, channels),
        nn.ReLU(),
        nn.Linear(channels, outputs),
        nn.Tanh(),
    )


def auxiliary_of_weights(state: Mapping[str, torch.Tensor]) -> AuxiliaryHeads:
    """`ResNet` 의 `state_dict` 에서 읽은 보조 머리. 키 이름은 아래 `ResNet` 의 모양을 따른다."""
    short_values = state.get("short_value_head.5.weight")
    return AuxiliaryHeads(
        soft_policy="soft_policy_head.3.weight" in state,
        opponent_policy="opponent_policy_head.3.weight" in state,
        short_values=0 if short_values is None else short_values.shape[0],
    )


class _Block(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = _convolution(channels, channels, 3)
        self.second = _convolution(channels, channels, 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.second(torch.relu(self.first(features)))
        return torch.relu(features + residual)


class ResNet(nn.Module):
    """공통 몸통(합성곱 + 잔차 블록) 위의 정책 머리와 tanh 가치 머리.

    BatchNorm 이 있어 평가할 때는 평가 모드로 넘긴다. 가중치 초기화는 torch 의 전역 난수를 쓴다.

    `auxiliary` 의 보조 머리는 `training_outputs` 만 계산한다. 원래 머리 뒤에 만들어, 있어도 몸통과
    원래 머리의 처음 가중치는 같다.
    """

    def __init__(
        self,
        tensor_shape: tuple[int, int, int],
        action_space_size: int,
        config: ResNetConfig,
        auxiliary: AuxiliaryHeads | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.auxiliary = auxiliary or AuxiliaryHeads()
        planes, height, width = tensor_shape
        squares = height * width
        self.body = nn.Sequential(
            _convolution(planes, config.channels, 3),
            nn.ReLU(),
            *(_Block(config.channels) for _ in range(config.blocks)),
        )
        self.policy_head = _policy_head(config.channels, squares, action_space_size)
        self.value_head = _value_head(config.channels, squares, 1)
        heads = self.auxiliary
        self.soft_policy_head = (
            _policy_head(config.channels, squares, action_space_size) if heads.soft_policy else None
        )
        self.opponent_policy_head = (
            _policy_head(config.channels, squares, action_space_size)
            if heads.opponent_policy
            else None
        )
        self.short_value_head = (
            _value_head(config.channels, squares, heads.short_values)
            if heads.short_values
            else None
        )

    def forward(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.body(boards)
        return self.policy_head(features), self.value_head(features).squeeze(1)

    def training_outputs(self, boards: torch.Tensor) -> TrainingOutputs:
        """보조 머리까지 모두 계산한다. 정책과 가치는 `forward` 와 같다."""
        features = self.body(boards)

        def output(head: nn.Module | None) -> torch.Tensor | None:
            return None if head is None else head(features)

        return TrainingOutputs(
            self.policy_head(features),
            self.value_head(features).squeeze(1),
            output(self.soft_policy_head),
            output(self.opponent_policy_head),
            output(self.short_value_head),
        )
