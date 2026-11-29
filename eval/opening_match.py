"""시작 판 대국을 여러 판 함께 두며 신경망 평가를 묶는다 (`eval.ladder.play_pair` 의 묶은 판).

미니 군의의 튜닝 점수(ADR-0010)는 시도마다 상대 패널과 수백 판을 둔다. 신경망으로 두는 쪽을 한
판씩 두면 탐색 한 번이 평가 수십 번이라 느리다. 여기서는 그 쪽의 탐색을 `ai.batched` 로 묶고,
상대는 보통의 `AI` 로 그 자리에서 둔다.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Sequence
from typing import TypeVar

from ai.base import AI
from ai.batched import EvaluationCache, Steps, run_batched
from ai.mcts import Search
from ai.network import Network
from eval.elo import PairScore
from games.base import Game, MoveT, PositionT

NameT = TypeVar("NameT", bound=Hashable)


def play_openings_together(
    game: Game[PositionT, MoveT],
    openings: Sequence[PositionT],
    player: tuple[NameT, Search[PositionT, MoveT]],
    opponent: tuple[NameT, Callable[[int], AI[PositionT, MoveT]]],
    *,
    network: Network,
    parallel: int,
    device: str = "cpu",
    cache: EvaluationCache | None = None,
) -> PairScore[NameT]:
    """`play_pair` 와 같은 대진을 `parallel` 판까지 함께 둔다. 시작 판마다 두 판이고, 대국의 순번은
    `2 * 시작 판 + (0: player 가 먼저, 1: 나중)` 이다.

    `player` 의 탐색은 temperature 0 이고 가장 많이 방문한 수가 여럿이면 대국의 순번을 시드로
    고른다(탐색이 수를 정하면 그 수). 판을 따로따로 평가하는 `network` 라면 `player` 가 순번을
    시드로 한 `MCTSAI` 인 `play_pair` 와 같은 대국이다. `search` 의 신경망은 쓰지 않고 `network` 가
    평가한다. `opponent` 는 순번을 받아 AI 를 만든다.
    """
    name, search = player
    other_name, other = opponent

    def one(index: int) -> Steps[int]:
        """대국 하나의 player 시점 결과: 이기면 1, 비기면 0, 지면 -1."""
        opening = openings[index // 2]
        seat = opening.player if index % 2 == 0 else opening.player.opponent
        tie_break, rival = random.Random(index), other(index)
        position = opening
        while (outcome := game.outcome(position)) is None:
            if position.player is seat:
                result = yield from search.search_steps(position)
                move = result.select_move(0.0, tie_break)
            else:
                move = rival.choose(position)
            position = game.apply_move(position, move)
        winner = outcome.winner
        return 0 if winner is None else (1 if winner is seat else -1)

    results = run_batched(
        (one(index) for index in range(2 * len(openings))),
        network,
        width=parallel,
        device=device,
        cache=cache,
    )
    return PairScore(name, other_name, results.count(1), results.count(0), results.count(-1))
