"""체크포인트: 학습이 세대마다 저장하는 가중치 파일.

이름은 `generation-0042.pt` 꼴이고 폴더 하나가 학습 한 번이다. 파일에는 `state_dict` 만 있어
신경망 구조는 가중치에서 읽어 낸다. 그래서 구조를 바꿔 학습한 체크포인트도 같은 방법으로 읽힌다.

학습을 잇는 데 필요한 나머지(`ResumeState`)는 같은 폴더의 `resume.pt` 하나에 체크포인트를 남길
때마다 덮어쓴다. 체크포인트 파일의 형식은 그대로다.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ai.resnet import ResNet, ResNetConfig, auxiliary_of_weights
from games.base import Game

_NAME = re.compile(r"generation-(\d+)\.pt")
RESUME_NAME = "resume.pt"


@dataclass(frozen=True)
class ResumeState:
    """마지막으로 남긴 체크포인트에서 학습을 잇는 데 필요한 것. 리플레이 버퍼는 담지 않는다."""

    # 마지막으로 남긴 체크포인트의 세대.
    generation: int
    optimizer: dict[str, Any]
    # 학습 루프 난수(`random.Random`)의 `getstate()`. 대국의 시드와 배치 추출이 모두 여기서 나온다.
    rng_state: tuple[Any, ...]
    # 학습 설정의 요약. 다른 설정의 학습을 이어 붙이지 않게 한다.
    config_hash: str
    # 기록을 이어 쓸 로거의 run 이름(wandb run id). 없으면 `None`.
    logger_run_id: str | None
    # 평균 내지 않은 가중치. 체크포인트가 가중치 평균일 때만 있다 (`ai.weight_average`).
    raw_weights: dict[str, torch.Tensor] | None = None


def checkpoint_path(directory: Path, generation: int) -> Path:
    """`directory` 에서 `generation` 세대의 체크포인트."""
    return directory / f"generation-{generation:04d}.pt"


def generation_of(path: Path) -> int | None:
    """`generation-0042.pt` 의 42. 체크포인트 이름이 아니면 `None` 이다."""
    match = _NAME.fullmatch(path.name)
    return int(match.group(1)) if match else None


def has_checkpoints(directory: Path) -> bool:
    return any(directory.glob("generation-*.pt"))


def generation_files(directory: Path) -> dict[int, Path]:
    """세대 번호 → 체크포인트, 번호 순. 하나도 없으면 `ValueError` 다."""
    files = {}
    for file in directory.glob("generation-*.pt"):
        generation = generation_of(file)
        if generation is not None:
            files[generation] = file
    if not files:
        raise ValueError(f"{directory} 에 체크포인트가 없다")
    return dict(sorted(files.items()))


def save_resume(directory: Path, state: ResumeState) -> Path:
    """`resume.pt` 를 덮어쓴다. 쓰다가 끊겨도 앞의 것이 남도록 다른 이름에 쓰고 바꾼다."""
    path = directory / RESUME_NAME
    partial = path.with_suffix(".partial")
    torch.save(asdict(state), partial)
    os.replace(partial, path)
    return path


def load_resume(directory: Path) -> ResumeState:
    """`directory` 의 `resume.pt`. 없으면 `FileNotFoundError` 다."""
    path = directory / RESUME_NAME
    if not path.is_file():
        raise FileNotFoundError(f"이어 할 학습 상태(`{RESUME_NAME}`)가 없다: {directory}")
    values = torch.load(path, map_location="cpu", weights_only=True)
    return ResumeState(**values)


def save_network(network: torch.nn.Module, directory: Path, generation: int) -> Path:
    path = checkpoint_path(directory, generation)
    torch.save(network.state_dict(), path)
    return path


def load_network(game: Game[Any, Any], path: Path) -> ResNet:
    """`game` 의 신경망으로 읽는다. 블록 수와 채널 수, 정책 출력의 모양, 보조 머리는
    가중치에서 읽는다. CPU 에 학습 모드로 올라오므로 쓰는 쪽이 장치와 평가 모드를 정한다."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    network = ResNet(
        game.tensor_shape,
        game.action_space_size,
        ResNetConfig.of_weights(state),
        auxiliary_of_weights(state),
    )
    network.load_state_dict(state)
    return network
