"""탐색 AI 의 말 가치표를 고르는 리그 (ADR-0010, 미들 군의는 ADR-0013).

uv run python -m scripts.compare_piece_values --workers 8
uv run python -m scripts.compare_piece_values --game middle-gungi --workers 8

후보(`scripts.shared.material.GAME_PIECE_VALUE_CANDIDATES`)마다 탐색 AI 를 만들어, 같은 깊이끼리
모든 쌍이 연습 시작 판에서 선후를 바꿔 둔다. 깊이는 기본 1·2 다. 대진마다 JSON 한 줄을 찍고,
마지막 줄이 후보마다의 승점(승 1, 무 0.5, 모든 깊이와 상대의 합)과 고른 후보다.

선택 규칙(결과를 보기 전에 정했다): 승점이 가장 큰 후보. 동점이면 처음 안(목록의 첫째)이 그 안에
있으면 그것, 없으면 후보 목록에서 앞의 것. 고른 값은 `GAME_PIECE_VALUES` 에 넣고 소유자가 확인한다.
시험 시작 판은 쓰지 않는다 — 마지막 성적을 재는 판이다.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Any

from eval.elo import PairScore
from eval.ladder import play_pair
from games.mini_gungi import Gungi
from scripts.shared.material import GAME_PIECE_VALUE_CANDIDATES, gungi_search_ai
from scripts.shared.openings import PRACTICE_OPENINGS, openings_for
from scripts.shared.setups import SETUPS

GAMES = tuple(GAME_PIECE_VALUE_CANDIDATES)


def choose(points: Mapping[str, float], order: Sequence[str], draft: str) -> str:
    """승점이 가장 큰 후보. 동점이면 처음 안(`draft`), 그다음 `order` 에서 앞의 것."""
    best = max(points.values())
    tied = [name for name in order if points[name] == best]
    return draft if draft in tied else tied[0]


def play_match(
    game_name: str, depth: int, first: str, second: str, number: int, opening: Any
) -> PairScore[str]:
    """시작 판 하나에서 `first` 와 `second` 의 탐색 AI 가 선후를 바꿔 두 판을 둔다."""
    game = SETUPS[game_name].game
    assert isinstance(game, Gungi)

    def player(name: str) -> Any:
        values = GAME_PIECE_VALUE_CANDIDATES[game_name][name]
        # 시작 판의 순번이 시드다. 선후를 바꾼 두 판이 같은 시드라, 똑같이 두는 두 후보는 승점을
        # 반씩 나눈다. 판마다 시드를 다르게 주면 먼저 적힌 후보가 늘 같은 자리·시드 조합을 받아
        # 깊이 1 에서 모든 대진이 55:45 가 됐다 (2026-11-30, 첫 리그).
        return lambda index: gungi_search_ai(game, depth, number, values)

    return play_pair(game, (first, player(first)), (second, player(second)), [opening])


def _play(job: tuple[str, int, str, str, int, Any]) -> PairScore[str]:
    return play_match(*job)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="탐색 AI 의 말 가치표 후보끼리 리그를 돌린다")
    parser.add_argument("--game", choices=GAMES, default=GAMES[0])
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--openings", type=int, default=50, help="연습 시작 판 수")
    parser.add_argument(
        "--candidates", nargs="+", help="리그에 넣을 후보. 기본은 그 게임의 후보 전부"
    )
    parser.add_argument("--workers", type=int, default=1, help="대국을 두는 프로세스 수")
    args = parser.parse_args(argv)
    if min([args.openings, args.workers, *args.depths]) < 1:
        parser.error("--depths·--openings·--workers 는 1 이상이다")
    known = list(GAME_PIECE_VALUE_CANDIDATES[args.game])
    candidates = list(dict.fromkeys(args.candidates or known))
    if not set(candidates) <= set(known):
        parser.error(f"{args.game} 의 후보가 아니다 (있는 후보: {', '.join(known)})")
    if len(candidates) < 2:
        parser.error("후보는 둘 이상이다")
    try:
        openings = openings_for(
            SETUPS[args.game], args.openings, opening_set_name=PRACTICE_OPENINGS
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    matches = [
        (depth, first, second)
        for depth in args.depths
        for first, second in combinations(candidates, 2)
    ]
    jobs = [
        (args.game, depth, first, second, number, opening)
        for depth, first, second in matches
        for number, opening in enumerate(openings.positions)
    ]
    if args.workers == 1:
        scores = [_play(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            scores = list(pool.map(_play, jobs))

    points = dict.fromkeys(candidates, 0.0)
    per_opening = len(openings.positions)
    for index, (depth, first, second) in enumerate(matches):
        chunk = scores[index * per_opening : (index + 1) * per_opening]
        wins = sum(score.wins for score in chunk)
        draws = sum(score.draws for score in chunk)
        losses = sum(score.losses for score in chunk)
        points[first] += wins + draws / 2
        points[second] += losses + draws / 2
        record = {"depth": depth, "player": first, "opponent": second}
        print(json.dumps({**record, "wins": wins, "draws": draws, "losses": losses}), flush=True)
    summary = {
        "game": args.game,
        "openings": {
            "set": PRACTICE_OPENINGS,
            "count": per_opening,
            "fingerprint": openings.fingerprint,
        },
        "depths": args.depths,
        "points": points,
        "chosen": choose(points, candidates, known[0]),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
