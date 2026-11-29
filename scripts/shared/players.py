"""평가 대국의 AI: 저장한 세대로 두는 쪽, 그 2·3위 수를 가끔 두어 약하게 한 쪽, 탐색 AI.

Elo(`scripts.rate`, `scripts.make_levels`), 채점(`scripts.grade`), 대국 화면의 난이도
(`scripts.shared.levels`)가 같은 AI 로 둔다.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai.checkpoint import load_network
from ai.gumbel import GumbelSearch
from ai.mcts import MCTS, MCTSAI, RunnerUpAI, Search, SearchResult
from ai.network import Network
from eval.alphabeta import AlphaBetaAI
from eval.ladder import MemoizedAI
from games.base import Game
from games.mini_gungi import Gungi
from scripts.shared.hyperparameters import EVALUATION_GUMBEL, EVALUATION_TEMPERATURE
from scripts.shared.material import gungi_search_ai
from scripts.shared.setups import SEARCH_METHODS, GameSetup

# 랜덤 AI 의 번호. 세대는 1 부터다.
RANDOM = 0
# 상대 패널의 탐색 AI 깊이 (ADR-0010).
SEARCH_DEPTHS = (1, 2, 3)
# 탐색 AI 를 두는 게임: 풀이가 없는 게임이다. 나노 군의와 틱택토에는 어느 깊이의 탐색 AI 보다 강한
# 완벽한 상대가 있다 (ADR-0010).
SEARCH_GAMES = ("mini-gungi",)


def search_number(depth: int) -> int:
    """Elo 대진에서 탐색 AI 깊이 `depth` 의 번호. 세대(1 부터)·랜덤 AI(0)와 겹치지 않게 음수다."""
    return -depth


def search_name(depth: int) -> str:
    return f"search-{depth}"


def search_player(setup: GameSetup, depth: int, seed: int) -> AlphaBetaAI[Any, Any]:
    """`depth` 수까지 보는 탐색 AI. 말 가치의 합으로 평가하고 잡기부터 본다. `SEARCH_GAMES` 밖의
    게임이면 `ValueError` 다."""
    game = setup.game
    if setup.name not in SEARCH_GAMES or not isinstance(game, Gungi):
        raise ValueError(
            f"{setup.name} 에는 탐색 AI 가 없다 (있는 게임: {', '.join(SEARCH_GAMES)})"
        )
    return gungi_search_ai(game, depth, seed)


def evaluation_search(
    game: Game[Any, Any],
    network: Network,
    *,
    simulations: int,
    method: str = "puct",
    device: str = "cpu",
) -> Search[Any, Any]:
    """평가 대국의 탐색. 루트 노이즈가 없다 — Gumbel 은 노이즈를 끈 `EVALUATION_GUMBEL` 이라
    같은 국면에서 늘 같은 수를 둔다 (ADR-0009)."""
    if method == "puct":
        return MCTS(game, network, simulations=simulations, device=device)
    if method == "gumbel":
        return GumbelSearch(
            game, network, simulations=simulations, config=EVALUATION_GUMBEL, device=device
        )
    raise ValueError(f"모르는 탐색 방식이다: {method!r} (고를 수 있는 것: {SEARCH_METHODS})")


def checkpoint_player(
    setup: GameSetup, path: Path, *, simulations: int, device: str, method: str = "puct"
) -> MemoizedAI[Any, Any]:
    """저장한 세대로 두는 평가용 AI. 국면마다 한 번만 탐색한다."""
    network = load_network(setup.game, path).to(device).eval()
    search = evaluation_search(
        setup.game, network, simulations=simulations, method=method, device=device
    )
    return MemoizedAI(MCTSAI(search, temperature=EVALUATION_TEMPERATURE, seed=0))


def checkpoint_search(
    setup: GameSetup, path: Path, *, simulations: int, device: str, method: str = "puct"
) -> Callable[[Any], SearchResult[Any]]:
    """저장한 세대의 국면마다 탐색 결과. 국면마다 한 번만 탐색한다."""
    network = load_network(setup.game, path).to(device).eval()
    search = evaluation_search(
        setup.game, network, simulations=simulations, method=method, device=device
    )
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
