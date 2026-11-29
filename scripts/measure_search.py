"""탐색 AI(ADR-0010)를 잰다: 깊이마다 수 하나의 시간과, 시험 시작 판에서 랜덤 AI 상대 성적.

uv run python -m scripts.measure_search --workers 8

깊이마다 JSON 한 줄이다. 수당 시간은 미니 초기 국면과 시험 시작 판 앞 `--timing-openings` 개에서
한 번씩 잰 값이다(작업자 1개, 다른 일을 하지 않을 때). 성적은 시작 판마다 탐색 AI 가 먼저 두는 판
(`first`)과 나중에 두는 판(`second`)을 하나씩 두어 자리마다 따로 센다. 시험 시작 판 100개면 자리마다
100판이다. 결과는 ADR-0010 의 완료 기준 1 에 적는다 — 깊이 1 이 랜덤 AI 를 이미 98판 이상 이기면
랜덤 AI 점검의 문턱을 100판 전승으로 올린다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from ai.episode import play_episode
from ai.random_play import RandomAI
from games.base import Player
from scripts.shared.openings import OPENING_SETS, openings_for
from scripts.shared.players import SEARCH_DEPTHS, SEARCH_GAMES, search_player
from scripts.shared.setups import SETUPS


def seconds_per_move(game_name: str, depth: int, positions: Sequence[Any]) -> list[float]:
    """국면마다 탐색 AI 가 수 하나를 고르는 데 걸린 초."""
    ai = search_player(SETUPS[game_name], depth, seed=0)
    seconds = []
    for position in positions:
        started = time.perf_counter()
        ai.choose(position)
        seconds.append(time.perf_counter() - started)
    return seconds


def play_opening(game_name: str, depth: int, number: int, opening: Any) -> dict[str, str]:
    """시작 판 하나에서 탐색 AI 가 먼저(`first`)·나중에(`second`) 둔 두 판의 결과(win·draw·loss)."""
    setup = SETUPS[game_name]
    results = {}
    for turn, label in enumerate(("first", "second")):
        index = 2 * number + turn
        seat = opening.player if label == "first" else opening.player.opponent
        search, rival = search_player(setup, depth, seed=index), RandomAI(setup.game, index)
        first, second = (search, rival) if seat is Player.FIRST else (rival, search)
        winner = play_episode(setup.game, first, second, start=opening).outcome.winner
        results[label] = "draw" if winner is None else ("win" if winner is seat else "loss")
    return results


def _play(arguments: tuple[str, int, int, Any]) -> dict[str, str]:
    return play_opening(*arguments)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="탐색 AI 의 수당 시간과 랜덤 AI 상대 성적을 잰다")
    parser.add_argument("--game", choices=SEARCH_GAMES, default=SEARCH_GAMES[0])
    parser.add_argument("--depths", type=int, nargs="+", default=list(SEARCH_DEPTHS))
    parser.add_argument("--openings", type=int, default=100, help="시험 시작 판 수")
    parser.add_argument("--opening-set", choices=OPENING_SETS, default=OPENING_SETS[0])
    parser.add_argument("--timing-openings", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1, help="대국을 두는 프로세스 수")
    args = parser.parse_args(argv)
    if min([args.openings, args.workers, *args.depths]) < 1 or args.timing_openings < 0:
        parser.error("--depths·--openings·--workers 는 1 이상, --timing-openings 는 0 이상이다")
    setup = SETUPS[args.game]
    try:
        openings = openings_for(setup, args.openings, opening_set_name=args.opening_set)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    timed = [setup.game.initial_position(), *openings.positions[: args.timing_openings]]

    for depth in args.depths:
        seconds = seconds_per_move(setup.name, depth, timed)
        jobs = [
            (setup.name, depth, number, opening)
            for number, opening in enumerate(openings.positions)
        ]
        started = time.perf_counter()
        if args.workers == 1:
            games = [_play(job) for job in jobs]
        else:
            with ProcessPoolExecutor(args.workers) as pool:
                games = list(pool.map(_play, jobs))
        counts = {
            label: {
                result: [game[label] for game in games].count(result)
                for result in ("win", "draw", "loss")
            }
            for label in ("first", "second")
        }
        record = {
            "game": setup.name,
            "depth": depth,
            "openings": {
                "set": args.opening_set,
                "count": len(openings.positions),
                "fingerprint": openings.fingerprint,
            },
            "seconds_per_move": {
                "initial": round(seconds[0], 4),
                "openings_mean": round(sum(seconds[1:]) / max(len(seconds) - 1, 1), 4),
                "openings_max": round(max(seconds[1:], default=0.0), 4),
            },
            "against_random": counts,
            "match_seconds": round(time.perf_counter() - started, 1),
            "workers": args.workers,
        }
        print(json.dumps(record, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
