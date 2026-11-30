"""미니 군의 튜닝의 상대 패널과 그 채점 (ADR-0010).

패널은 랜덤 AI, 탐색 AI 깊이 1·2·3, 짧은 학습(티켓 01)의 마지막 세대다. 점수는 연습 시작 판에서
상대마다 선후를 바꿔 둔 승점(승 1, 무 0.5)의 합이다. 상대가 고정이라 패널 Elo 와 같은 순서를 준다.
Optuna 를 시작한 뒤에는 패널을 바꾸지 않는다 — study 에 패널의 지문(`panel_fingerprint`)을 남겨
다르면 멈춘다.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ai.base import AI
from ai.batched import EvaluationCache
from ai.checkpoint import load_network
from ai.random_play import RandomAI
from eval.opening_match import play_openings_together
from scripts.shared.hyperparameters import GRADE_EVALUATION_CACHE, GRADE_PARALLEL_TRIALS
from scripts.shared.material import piece_values_fingerprint
from scripts.shared.openings import PRACTICE_OPENINGS, openings_for
from scripts.shared.players import (
    SEARCH_DEPTHS,
    checkpoint_player,
    evaluation_search,
    search_name,
    search_player,
)
from scripts.shared.setups import GameSetup

RANDOM_NAME = "random"
CHECKPOINT_NAME = "short-run"
# 연습 시작 판 50개 = 상대마다 100판.
PANEL_OPENINGS = 50
# 신경망 상대가 없는 패널. 탐색 AI 는 깊이 3 도 수당 15ms 안팎이라 싸다 (ADR-0010).
CHEAP_OPPONENTS = (RANDOM_NAME, *(search_name(depth) for depth in SEARCH_DEPTHS))
PANEL_OPPONENTS = (*CHEAP_OPPONENTS, CHECKPOINT_NAME)


@dataclass(frozen=True)
class Panel:
    """채점에 쓰는 상대들. `checkpoint` 는 다섯 번째 상대의 체크포인트와 탐색 방식이다."""

    checkpoint: Path
    checkpoint_method: str
    # 다섯 번째 상대의 sha256. 같은 파일인지 가른다.
    checkpoint_sha256: str


# 티켓 01 의 짧은 학습에서 고른 방식의 마지막 세대 (ADR-0010). 경로는 저장소 기준이다(git 제외).
# ADR-0011 의 배치로 다시 돌린 짧은 학습(Gumbel, 시드 0)의 50세대 (2026-11-30). Optuna 를 시작하면
# 바꾸지 않는다.
MINI_PANEL = Panel(
    Path("checkpoints/mini-short-adr11-gumbel/generation-0050.pt"),
    "gumbel",
    "430007595465701b343aa50bd136c0b8f85e404800f01dd37dee44d0805aa51b",
)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_fingerprint(panel: Panel, openings_fingerprint: str) -> str:
    """패널을 정하는 것 모두: 가치표, 탐색 AI 깊이, 다섯 번째 상대, 시작 판."""
    text = json.dumps(
        {
            "piece_values": piece_values_fingerprint(),
            "search_depths": list(SEARCH_DEPTHS),
            "checkpoint_sha256": panel.checkpoint_sha256,
            "checkpoint_method": panel.checkpoint_method,
            "openings": openings_fingerprint,
        },
        sort_keys=True,
    )
    return hashlib.sha256(text.encode()).hexdigest()


def panel_scorer(
    setup: GameSetup,
    panel: Panel,
    *,
    simulations: int,
    device: str,
    openings: int = PANEL_OPENINGS,
) -> tuple[str, Callable[[Path, str, Sequence[str]], dict[str, float]]]:
    """`(패널 지문, 채점 함수)`. 채점 함수는 `(체크포인트, 탐색 방식, 상대 이름들)` 을 받아
    상대마다의 승점과 합(`total`)을 돌려준다. 패널의 체크포인트 파일이 지문과 다르면
    `ValueError` 다."""
    if file_sha256(panel.checkpoint) != panel.checkpoint_sha256:
        raise ValueError(f"상대 패널의 체크포인트가 바뀌었다: {panel.checkpoint}")
    chosen = openings_for(setup, openings, opening_set_name=PRACTICE_OPENINGS)
    fingerprint = panel_fingerprint(panel, chosen.fingerprint)
    fifth = checkpoint_player(
        setup,
        panel.checkpoint,
        simulations=simulations,
        device=device,
        method=panel.checkpoint_method,
    )
    opponents: dict[str, Callable[[int], AI[Any, Any]]] = {
        RANDOM_NAME: lambda index: RandomAI(setup.game, index),
        CHECKPOINT_NAME: lambda index: fifth,
    }
    for depth in SEARCH_DEPTHS:
        opponents[search_name(depth)] = lambda index, depth=depth: search_player(
            setup, depth, seed=index
        )

    def score(path: Path, method: str, names: Sequence[str]) -> dict[str, float]:
        network = load_network(setup.game, path).to(device).eval()
        search = evaluation_search(
            setup.game, network, simulations=simulations, method=method, device=device
        )
        cache = EvaluationCache(GRADE_EVALUATION_CACHE)
        points: dict[str, float] = {}
        with torch.inference_mode():
            for name in names:
                result = play_openings_together(
                    setup.game,
                    chosen.positions,
                    ("graded", search),
                    (name, opponents[name]),
                    network=network,
                    parallel=GRADE_PARALLEL_TRIALS,
                    device=device,
                    cache=cache,
                )
                points[name] = result.wins + result.draws / 2
        return {**points, "total": sum(points.values())}

    return fingerprint, score
