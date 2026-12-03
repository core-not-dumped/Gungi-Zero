"""합법수의 자리만 담은 정책 타깃을 행동 공간 전체로 펼친다. 줄이기 전의 학습 샘플의 모양이다."""

import numpy as np
import numpy.typing as npt

from ai.self_play import TrainingSample
from games.base import Game


def dense_policy(game: Game, sample: TrainingSample) -> npt.NDArray[np.float32]:
    """`(action_space_size,)` 정책 타깃."""
    policy = np.zeros(game.action_space_size, dtype=np.float32)
    for index, probability in zip(sample.policy.indices, sample.policy.probabilities, strict=True):
        policy[index] = probability
    return policy


def legal_mask(game: Game, sample: TrainingSample) -> npt.NDArray[np.bool_]:
    """`(action_space_size,)` 합법수 마스크."""
    mask = np.zeros(game.action_space_size, dtype=bool)
    for index in sample.policy.indices:
        mask[index] = True
    return mask
