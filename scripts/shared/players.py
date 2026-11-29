"""평가 대국의 AI: 저장한 세대로 두는 쪽과, 그 2·3위 수를 가끔 두어 약하게 한 쪽.

Elo(`scripts.rate`, `scripts.make_levels`), 채점(`scripts.grade`), 대국 화면의 난이도
(`scripts.shared.levels`)가 같은 AI 로 둔다.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai.checkpoint import load_network
from ai.mcts import MCTS, MCTSAI, RunnerUpAI, SearchResult
from eval.ladder import MemoizedAI
from scripts.shared.hyperparameters import EVALUATION_TEMPERATURE
from scripts.shared.setups import GameSetup

# 랜덤 AI 의 번호. 세대는 1 부터다.
RANDOM = 0


def checkpoint_player(
    setup: GameSetup, path: Path, *, simulations: int, device: str
) -> MemoizedAI[Any, Any]:
    """저장한 세대로 두는 평가용 MCTS AI. 국면마다 한 번만 탐색한다."""
    network = load_network(setup.game, path).to(device).eval()
    search = MCTS(setup.game, network, simulations=simulations, device=device)
    return MemoizedAI(MCTSAI(search, temperature=EVALUATION_TEMPERATURE, seed=0))


def checkpoint_search(
    setup: GameSetup, path: Path, *, simulations: int, device: str
) -> Callable[[Any], SearchResult[Any]]:
    """저장한 세대의 국면마다 탐색 결과. 국면마다 한 번만 탐색한다."""
    network = load_network(setup.game, path).to(device).eval()
    search = MCTS(setup.game, network, simulations=simulations, device=device)
    results: dict[Any, SearchResult[Any]] = {}

    def result(position: Any) -> SearchResult[Any]:
        if position not in results:
            results[position] = search.search(position)
        return results[position]

    return result


def runner_up_player(
    search: Callable[[Any], SearchResult[Any]],
    probability: float,
    seed: int,
    *,
    runner_ups: int,
    min_share: float,
) -> RunnerUpAI[Any, Any]:
    """`probability` 의 확률로 1위 대신 2위부터 `1 + runner_ups` 위까지의 수(방문 비율
    `min_share` 이상)를 두는 AI. 대국 화면의 난이도와 그 점수를 잴 때 쓴다."""
    return RunnerUpAI(search, probability, runner_ups=runner_ups, min_share=min_share, seed=seed)
