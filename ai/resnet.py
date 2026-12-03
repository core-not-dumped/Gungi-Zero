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
# 곱하는 정책 출력에서 칸마다의 특징 수.
PRODUCT_FEATURES = 64

# 정책 출력의 모양. 첫 번째(행동 공간 전체를 한 번에 내는 것)가 기본이고 나노와 미니가 쓴다.
# 나머지는 옮기기와 놓기로 나눈 것이다 (ADR-0013): "planes" 는 출발 칸마다 도착 칸의 값을 내고,
# "products" 는 출발 칸과 도착 칸의 특징을 곱한다.
SPLIT_POLICY_HEADS = ("planes", "products")
POLICY_HEADS = ("flat", *SPLIT_POLICY_HEADS)


@dataclass(frozen=True, slots=True)
class ResNetConfig:
    """게임마다 다른 구조 설정."""

    blocks: int
    channels: int
    # 정책 출력의 모양 (`POLICY_HEADS`). 부드러운 정책과 상대의 다음 수의 머리도 같은 모양이다.
    policy_head: str = POLICY_HEADS[0]

    def __post_init__(self) -> None:
        if self.blocks < 1 or self.channels < 1:
            raise ValueError(f"블록 수와 채널 수는 1 이상이다: {self}")
        if self.policy_head not in POLICY_HEADS:
            raise ValueError(f"모르는 정책 출력이다: {self.policy_head!r} ({POLICY_HEADS})")

    @classmethod
    def of_weights(cls, state: Mapping[str, torch.Tensor]) -> ResNetConfig:
        """`ResNet` 의 `state_dict` 에서 읽은 구조. 키 이름은 아래 `ResNet` 의 모양을 따른다."""
        return cls(
            blocks=sum(name.endswith(".first.0.weight") for name in state),
            channels=state["body.0.0.weight"].shape[0],
            policy_head=_policy_head_of_weights(state),
        )


def _convolution(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    """판 크기를 지키는 합성곱과 BatchNorm."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(outputs),
    )


def _policy_head_of_weights(state: Mapping[str, torch.Tensor]) -> str:
    if "policy_head.output.moves.weight" in state:
        return "planes"
    if "policy_head.output.sources.weight" in state:
        return "products"
    return "flat"


def _policy_head(config: ResNetConfig, squares: int, action_space_size: int) -> nn.Module:
    if config.policy_head != "flat":
        return _SplitPolicy(config, squares, action_space_size)
    return nn.Sequential(
        _convolution(config.channels, POLICY_PLANES, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(POLICY_PLANES * squares, action_space_size),
    )


class _SplitPolicy(nn.Module):
    """옮기기와 놓기로 나눈 정책 출력 (ADR-0013).

    행동 인덱스는 옮기기 `쌓기 여부 * 칸 * 칸 + 출발 칸 * 칸 + 도착 칸` 뒤에 놓기
    `종류 * 칸 + 도착 칸` 이 이어진다고 본다. 칸 번호는 `(H, W)` 를 편 순서다. 쌓기 여부의 수와 손패
    종류의 수는 행동 공간의 크기에서 나오고, 놓기가 없어도 된다.
    """

    def __init__(self, config: ResNetConfig, squares: int, action_space_size: int) -> None:
        super().__init__()
        stack_choices, rest = divmod(action_space_size, squares**2)
        kinds, extra = divmod(rest, squares)
        if not stack_choices or extra:
            raise ValueError(
                f"칸 {squares}개의 옮기기와 놓기로 나눌 수 없는 행동 공간이다: {action_space_size}"
            )
        channels = config.channels
        self.features = nn.Sequential(_convolution(channels, channels, 3), nn.ReLU())
        self.output = (_Planes if config.policy_head == "planes" else _Products)(
            channels, squares, stack_choices, kinds
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(self.features(features))


class _Planes(nn.Module):
    """출발 칸마다 (쌓기 여부, 도착 칸)의 값을 내고, 도착 칸마다 놓을 종류의 값을 낸다."""

    def __init__(self, channels: int, squares: int, stack_choices: int, kinds: int) -> None:
        super().__init__()
        self._stack_choices, self._squares = stack_choices, squares
        self.moves = nn.Conv2d(channels, stack_choices * squares, 1)
        self.drops = nn.Conv2d(channels, kinds, 1) if kinds else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        squares = self._squares
        # (판, 쌓기 여부, 도착 칸, 출발 칸) 을 행동 인덱스의 순서(출발 칸이 먼저)로 바꾼다.
        targets = self.moves(features).reshape(-1, self._stack_choices, squares, squares)
        moves = targets.transpose(2, 3).flatten(1)
        return _with_drops(moves, self.drops, features)


class _Products(nn.Module):
    """쌓기 여부마다 출발 칸의 특징과 도착 칸의 특징을 곱한다. 도착 칸마다 놓을 종류의 값도 낸다."""

    def __init__(self, channels: int, squares: int, stack_choices: int, kinds: int) -> None:
        super().__init__()
        self._shape = (-1, stack_choices, PRODUCT_FEATURES, squares)
        self.sources = nn.Conv2d(channels, stack_choices * PRODUCT_FEATURES, 1)
        self.targets = nn.Conv2d(channels, stack_choices * PRODUCT_FEATURES, 1)
        self.drops = nn.Conv2d(channels, kinds, 1) if kinds else None

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        sources = self.sources(features).reshape(self._shape).transpose(2, 3)
        targets = self.targets(features).reshape(self._shape)
        # 특징 수가 많아도 값이 커지지 않게 나눈다.
        moves = (sources @ targets / PRODUCT_FEATURES**0.5).flatten(1)
        return _with_drops(moves, self.drops, features)


def _with_drops(
    moves: torch.Tensor, drops: nn.Module | None, features: torch.Tensor
) -> torch.Tensor:
    """옮기기 뒤에 놓기를 잇는다. 확률로 바꾸는 것은 받는 쪽이 한 번에 한다."""
    if drops is None:
        return moves
    return torch.cat([moves, drops(features).flatten(1)], dim=1)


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
        soft_policy=any(name.startswith("soft_policy_head.") for name in state),
        opponent_policy=any(name.startswith("opponent_policy_head.") for name in state),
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
        self.policy_head = _policy_head(config, squares, action_space_size)
        self.value_head = _value_head(config.channels, squares, 1)
        heads = self.auxiliary
        self.soft_policy_head = (
            _policy_head(config, squares, action_space_size) if heads.soft_policy else None
        )
        self.opponent_policy_head = (
            _policy_head(config, squares, action_space_size) if heads.opponent_policy else None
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
