"""학습의 손실. 학습 샘플의 배치와 신경망의 출력에서 머리마다의 손실과 그 합을 구한다.

정책과 가치는 늘 배운다. 나머지 머리는 **보조 머리**(`CONTEXT.md`)이고 `TrainingConfig` 의 손실
가중이 0 보다 클 때만 배운다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from ai.network import AuxiliaryHeads, AuxiliaryNetwork, TrainingOutputs, to_tensor
from ai.self_play import TrainingSample

if TYPE_CHECKING:
    from ai.training import TrainingConfig

# 부드러운 정책의 타깃은 정책 타깃을 이만큼 제곱해 다시 나눈 것이다 (KataGo).
SOFT_POLICY_EXPONENT = 0.25


@dataclass(frozen=True)
class Losses:
    """배치 하나의 손실."""

    # 손실 가중을 곱해 더한 것. 학습은 이것을 줄인다.
    total: torch.Tensor
    # 머리 이름 → 손실 가중을 곱하지 않은 손실. 배치에 배울 샘플이 없는 머리는 빠진다.
    parts: dict[str, torch.Tensor]

    def as_floats(self) -> dict[str, float]:
        """`total` 을 더한 손실의 값."""
        return {name: loss.item() for name, loss in {"total": self.total, **self.parts}.items()}


def check_heads(network: torch.nn.Module, config: TrainingConfig) -> None:
    """보조 머리를 배우는데 `network` 의 머리가 설정과 다르면 `ValueError` 다.

    없는 머리를 조용히 건너뛰지 않는다. 하나도 배우지 않으면 신경망에 머리가 있어도 된다.
    """
    wanted = config.auxiliary_heads
    if wanted != AuxiliaryHeads() and getattr(network, "auxiliary", None) != wanted:
        raise ValueError(f"신경망의 보조 머리가 설정과 다르다: {wanted}")


def batch_losses(
    network: torch.nn.Module,
    batch: Sequence[TrainingSample],
    config: TrainingConfig,
    device: torch.device | str,
) -> Losses:
    """`batch` 의 손실. `network` 에는 `config.auxiliary_heads` 의 보조 머리가 있다."""
    boards = to_tensor([sample.board for sample in batch], device)
    masks = to_tensor([sample.legal_mask for sample in batch], device)
    policies = to_tensor([sample.policy for sample in batch], device)
    values = to_tensor(
        [np.float32(_value_target(sample, config.value_mix)) for sample in batch], device
    )

    outputs = _outputs(network, boards, config.auxiliary_heads)
    policy_loss = _legal_cross_entropy(outputs.policy, masks, policies)
    value_loss = torch.nn.functional.mse_loss(outputs.value, values)
    total = policy_loss + value_loss
    parts = {"policy": policy_loss, "value": value_loss}

    if outputs.soft_policy is not None:
        roots = policies**SOFT_POLICY_EXPONENT
        soft = roots / roots.sum(dim=1, keepdim=True)
        loss = _legal_cross_entropy(outputs.soft_policy, masks, soft)
        total = total + config.soft_policy_weight * loss
        parts["soft_policy"] = loss

    if outputs.opponent_policy is not None:
        loss = _opponent_loss(outputs.opponent_policy, batch)
        if loss is not None:
            total = total + config.opponent_policy_weight * loss
            parts["opponent_policy"] = loss

    if outputs.short_values is not None:
        targets = to_tensor(
            [np.array(sample.short_values, dtype=np.float32) for sample in batch], device
        )
        errors = ((outputs.short_values - targets) ** 2).mean(dim=0)
        total = total + config.short_value_weight * errors.sum()
        for horizon, error in zip(config.short_value_horizons, errors, strict=True):
            parts[f"short_value_{horizon:g}"] = error

    return Losses(total, parts)


def _outputs(
    network: torch.nn.Module, boards: torch.Tensor, heads: AuxiliaryHeads
) -> TrainingOutputs:
    """배우는 머리의 출력. 보조 머리를 배우지 않으면 정책과 가치만 부른다."""
    if heads == AuxiliaryHeads():
        policy, value = network(boards)
        return TrainingOutputs(policy, value)
    assert isinstance(network, AuxiliaryNetwork)
    return network.training_outputs(boards)


def _value_target(sample: TrainingSample, mix: float) -> float:
    """최종 결과에 탐색 가치를 `mix` 만큼 섞은 가치 타깃."""
    if not mix:
        return sample.value
    assert sample.search_value is not None
    return (1 - mix) * sample.value + mix * sample.search_value


def _legal_cross_entropy(
    logits: torch.Tensor, masks: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """MCTS 처럼 합법수만의 softmax 로 잰 교차 엔트로피."""
    # 불법수는 -inf 대신 가장 작은 유한값으로 가려 `0 * log 0` 이 NaN 이 되지 않게 한다.
    masked = logits.masked_fill(~masks, torch.finfo(logits.dtype).min)
    return -(targets * torch.log_softmax(masked, dim=1)).sum(dim=1).mean()


def _opponent_loss(logits: torch.Tensor, batch: Sequence[TrainingSample]) -> torch.Tensor | None:
    """다음 수의 정책의 교차 엔트로피. 다음 수가 있는 샘플의 평균이고, 하나도 없으면 `None` 이다.

    상대의 합법수는 지금 둘 수에 달려 있어 합법수로 가리지 않는다.
    """
    rows = [number for number, sample in enumerate(batch) if sample.opponent_policy is not None]
    if not rows:
        return None
    replies = [sample.opponent_policy for sample in batch if sample.opponent_policy is not None]
    row_of_entry = np.repeat(rows, [len(reply.indices) for reply in replies])
    actions = np.concatenate([reply.indices for reply in replies]).astype(np.int64)
    probabilities = np.concatenate([reply.probabilities for reply in replies])
    log_policy = torch.log_softmax(logits, dim=1)
    chosen = log_policy[
        torch.from_numpy(row_of_entry.astype(np.int64)).to(logits.device),
        torch.from_numpy(actions).to(logits.device),
    ]
    return -(torch.from_numpy(probabilities).to(logits.device) * chosen).sum() / len(rows)
