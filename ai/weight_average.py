"""학습하는 신경망의 가중치 평균. 자가 대국과 체크포인트가 이것을 쓴다."""

from __future__ import annotations

import copy

import torch


class WeightAverage:
    """`network` 의 가중치를 따라가는 평균. 처음 평균은 지금 가중치이고 장치도 같다.

    BatchNorm 의 통계도 평균 내고, 정수 값(배치를 센 수)은 그대로 복사한다.
    """

    def __init__(self, network: torch.nn.Module, decay: float) -> None:
        # 평균 가중치를 담은 신경망. 평가 모드다.
        self.network = copy.deepcopy(network).eval()
        self._source = network
        self._decay = decay

    @torch.no_grad()
    def update(self) -> None:
        """`평균 = decay x 평균 + (1 - decay) x 지금 가중치`. 학습 스텝마다 한 번 부른다."""
        current = self._source.state_dict()
        for name, average in self.network.state_dict().items():
            if average.is_floating_point():
                average.lerp_(current[name], 1 - self._decay)
            else:
                average.copy_(current[name])
