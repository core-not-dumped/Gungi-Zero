"""학습하는 신경망의 가중치 평균. 자가 대국과 체크포인트가 이것을 쓴다."""

from __future__ import annotations

import copy

import torch


class WeightAverage:
    """`network` 의 가중치를 따라가는 평균. 처음 평균은 지금 가중치이고 장치도 같다.

    BatchNorm 의 통계도 평균 내고, 정수 값(배치를 센 수)은 그대로 복사한다.

    학습 초반에는 `decay` 보다 빨리 따라간다: `t` 번째 스텝에서 남기는 비율은
    `min(decay, (1 + t) / (10 + t))` 다(TensorFlow 의 `ExponentialMovingAverage` 와 같은 식). 그러지
    않으면 배우기 전 가중치가 여러 세대 동안 평균에 많이 남는다. decay 0.999 로 250 스텝이면
    78% 다.
    `steps` 는 이미 배운 스텝 수이고 이어 할 때만 0 이 아니다.
    """

    def __init__(self, network: torch.nn.Module, decay: float, *, steps: int = 0) -> None:
        # 평균 가중치를 담은 신경망. 평가 모드다.
        self.network = copy.deepcopy(network).eval()
        self._source = network
        self._decay = decay
        self._steps = steps

    @torch.no_grad()
    def update(self) -> None:
        """`평균 = d x 평균 + (1 - d) x 지금 가중치`. 학습 스텝마다 한 번 부른다."""
        self._steps += 1
        decay = min(self._decay, (1 + self._steps) / (10 + self._steps))
        current = self._source.state_dict()
        for name, average in self.network.state_dict().items():
            if average.is_floating_point():
                average.lerp_(current[name], 1 - decay)
            else:
                average.copy_(current[name])
