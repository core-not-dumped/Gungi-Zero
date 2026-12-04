"""학습 한 번을 차린다: 설정을 로거에 남기고 처음 가중치부터(또는 이어서) 세대 루프를 돌린다."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ai.logger import Logger, MemoryLogger
from ai.network import PRECISIONS
from ai.resnet import POLICY_HEADS, ResNet
from ai.training import seed_everything, train
from scripts.shared.engines import self_player
from scripts.shared.loggers import PrintingLogger
from scripts.shared.self_play_starts import self_play_start
from scripts.shared.setups import GameSetup

CHECKPOINT_ROOT = Path("checkpoints")

# 켠 학습 방법의 계산의 판. 바꾸면 올려서 앞뒤의 계산을 섞어 이어 하지 못하게 한다. 1 은 M3·M4 가
# 루트 Q 를, M5 가 세대마다의 평균을, M7 이 처음부터 고정한 비율을 쓰던 것이다 (2026-12-02 까지).
METHODS_VERSION = 2

# 이어 할 때 달라도 되는 기록. 세대 수는 늘려 잇고, 장치는 두는 수를 바꾸지 않는다 (ADR-0008).
_RESUMABLE_CHANGES = ("generations", "device")

# 이어 하기 옵션의 도움말. 명령마다 같다.
RESUME_HELP = (
    "--checkpoint-dir 의 마지막 저장 세대부터 --generations 세대까지 잇는다. "
    "설정이 다르면 멈춘다. 리플레이 버퍼는 저장하지 않아 빈 버퍼에서 다시 채우므로, "
    "끊기지 않은 학습과 가중치가 다를 수 있다"
)


def config_hash(settings: Mapping[str, Any]) -> str:
    """학습 설정의 요약. 이어 할 때 달라도 되는 값(`_RESUMABLE_CHANGES`)은 넣지 않는다."""
    kept = {key: value for key, value in settings.items() if key not in _RESUMABLE_CHANGES}
    training = kept.get("training")
    # 기본(Python)은 적지 않는다. 엔진을 고르기 전의 `resume.pt` 를 계속 이을 수 있게 한다. 정책
    # 출력의 모양도 같다.
    if isinstance(training, Mapping) and training.get("self_play_engine") == "python":
        training = {k: v for k, v in training.items() if k != "self_play_engine"}
        kept["training"] = training
    # 정밀도도 기본(fp32)은 적지 않는다. 정밀도를 고르기 전의 `resume.pt` 를 이을 수 있게 한다.
    if isinstance(training, Mapping) and training.get("precision") == PRECISIONS[0]:
        kept["training"] = {k: v for k, v in training.items() if k != "precision"}
    network = kept.get("network")
    if isinstance(network, Mapping) and network.get("policy_head") == POLICY_HEADS[0]:
        kept["network"] = {k: v for k, v in network.items() if k != "policy_head"}
    text = json.dumps(kept, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def run(
    setup: GameSetup,
    *,
    logger: Logger,
    generations: int,
    checkpoint_dir: Path,
    seed: int,
    device: str = "cpu",
    resume: bool = False,
    logger_run_id: str | None = None,
) -> ResNet:
    """설정을 로거에 남기고 처음 가중치부터 학습한다. 마지막 세대의 신경망을 돌려준다.

    `resume` 이면 `checkpoint_dir` 의 마지막 저장 세대부터 잇는다 (`ai.training.train`).
    `logger_run_id` 는 다음에 이을 때 같은 기록(wandb run)에 쓰도록 `resume.pt` 에 남긴다.
    """
    player = self_player(setup.game, setup.training)
    settings = {
        "game": setup.name,
        "seed": seed,
        "device": device,
        "generations": generations,
        "variant": setup.variant,
        "network": asdict(setup.network),
        "training": asdict(setup.training),
        "methods_version": METHODS_VERSION,
        # 나머지 비율은 도달 가능하고 끝나지 않은 상태에서 균등하게 뽑는다.
        "self_play_start": _start_settings(setup),
    }
    logger.config({**settings, "resumed": True} if resume else settings)
    seed_everything(seed)
    network = ResNet(
        setup.game.tensor_shape,
        setup.game.action_space_size,
        setup.network,
        setup.training.auxiliary_heads,
    )
    start_position = self_play_start(setup)
    train(
        setup.game,
        network,
        setup.training,
        generations=generations,
        logger=logger,
        end_reason=setup.end_reason,
        checkpoint_dir=checkpoint_dir,
        seed=seed,
        device=device,
        start_position=start_position,
        resume=resume,
        config_hash=config_hash(settings),
        logger_run_id=logger_run_id,
        player=player,
    )
    return network


def _start_settings(setup: GameSetup) -> dict[str, Any]:
    """자가 대국 시작 판의 규칙. 무작위로 걷는 게임만 수의 범위가 붙는다."""
    settings: dict[str, Any] = {"initial_fraction": setup.initial_start_fraction}
    if setup.start_walk_plies is not None:
        settings["walk_plies"] = list(setup.start_walk_plies)
    return settings


def new_checkpoint_dir(game: str, seed: int) -> Path:
    """학습마다 새로 만드는 기본 체크포인트 폴더."""
    started = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return CHECKPOINT_ROOT / f"{game}-seed{seed}-{started}"


def print_records(logger: MemoryLogger) -> None:
    """설정 한 줄과 기록마다 한 줄을 JSON 으로 찍는다."""
    printer = PrintingLogger()
    printer.config(logger.configuration)
    for step, metrics in logger.records:
        printer.log(metrics, step)
