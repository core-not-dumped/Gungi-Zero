"""pygame 대국 화면을 연다.

uv run python -m scripts.play

상대는 랜덤 AI 와 탐색 AI 깊이 1·2·3(ADR-0010)이다. `levels/<게임>.json`(`scripts.make_levels` 가
만든다)이 있으면 그 판에서는 Elo 난이도도 고를 수 있다. `puzzles/nano-gungi.json`
(`scripts.make_puzzles`)과 풀이가 있으면 나노 군의에서 묘수풀이를 고를 수 있다. 난이도 단계가
있는 판에서는 사람 차례에 가장 강한 신경망의 추천수를 확률로 볼 수 있다.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ai.random_play import RandomAI
from games.mini_gungi import MINI_GUNGI, Gungi
from games.nano_gungi import NANO_GUNGI
from scripts.shared.material import gungi_search_ai
from ui.app import Advisor, App, OpponentFactory, Puzzle, PuzzleBook, run
from ui.session import Opponent

# 첫 번째가 기본이다.
VARIANTS = (("나노 3x4", Gungi(NANO_GUNGI)), ("미니 5x5", Gungi(MINI_GUNGI)))


# 난이도 단계를 읽는 게임. 나머지 판에는 학습한 상대가 없다.
LEVEL_GAMES = {VARIANTS[0][0]: "nano-gungi", VARIANTS[1][0]: "mini-gungi"}

OPPONENT_NAME = "랜덤 AI"


def random_opponent(game: Gungi, seed: int) -> Opponent:
    return RandomAI(game, seed).choose


# 화면에서 고르는 탐색 AI 의 깊이. 상대 패널(`scripts.shared.players.SEARCH_DEPTHS`)과 같다.
SEARCH_DEPTHS = (1, 2, 3)


def search_opponent(depth: int) -> OpponentFactory:
    return lambda game, seed: gungi_search_ai(game, depth, seed).choose


def with_search_opponents(
    levels: dict[str, list[tuple[str, OpponentFactory]]],
) -> dict[str, list[tuple[str, OpponentFactory]]]:
    """판마다 랜덤 AI 바로 뒤에 탐색 AI 를 넣는다. 난이도 단계가 없는 판은 랜덤 AI 와 탐색 AI 다.
    탐색 AI 와 Elo 단계 사이의 강약은 재지 않았다."""
    searches = [(f"탐색 {depth}수", search_opponent(depth)) for depth in SEARCH_DEPTHS]
    offered = {}
    for variant, _ in VARIANTS:
        first, *rest = levels.get(variant, [(OPPONENT_NAME, random_opponent)])
        offered[variant] = [first, *searches, *rest]
    return offered


def level_options(directory: Path) -> dict[str, list[tuple[str, OpponentFactory]]]:
    """저장한 난이도 단계를 화면의 판마다의 선택지로. 파일이 없는 판은 빠진다."""
    found = {
        variant: path
        for variant, game in LEVEL_GAMES.items()
        if (path := directory / f"{game}.json").is_file()
    }
    if not found:
        return {}
    # torch 는 난이도가 있을 때만 읽는다.
    from scripts.shared.levels import level_name, load_levels, opponent_factory
    from scripts.shared.setups import SETUPS

    offered = {}
    for variant, path in found.items():
        levels = load_levels(path)
        setup = SETUPS[levels.game]
        options: list[tuple[str, OpponentFactory]] = [("Elo 0", random_opponent)]
        for level in levels.levels:
            options.append((level_name(level), opponent_factory(setup, level)))
        offered[variant] = options
    return offered


def advisors(directory: Path) -> dict[str, Advisor]:
    """난이도 단계의 가장 강한 신경망으로 판마다의 AI 추천수. 단계 파일이 없는 판은 빠진다."""
    found = {
        variant: path
        for variant, game in LEVEL_GAMES.items()
        if (path := directory / f"{game}.json").is_file()
    }
    if not found:
        return {}
    from scripts.shared.hyperparameters import ADVICE_SIMULATIONS
    from scripts.shared.levels import advisor, load_levels
    from scripts.shared.setups import SETUPS

    offered: dict[str, Advisor] = {}
    for variant, path in found.items():
        levels = load_levels(path)
        advise = advisor(SETUPS[levels.game], levels, simulations=ADVICE_SIMULATIONS)
        if advise is not None:
            offered[variant] = advise
    return offered


def puzzle_books(path: Path, solution: Path) -> dict[str, PuzzleBook]:
    """묘수풀이 파일을 나노 군의 판의 묘수풀이로. 파일이나 풀이가 없으면 비어 있다."""
    if not path.is_file():
        return {}
    from scripts.shared.puzzles import TIERS, load_puzzles, replay, theoretical_winner
    from scripts.shared.setups import SETUPS
    from scripts.shared.solution import load_solution_once

    setup = SETUPS["nano-gungi"]
    try:
        answers = load_solution_once(setup, solution)
        puzzles = load_puzzles(path)
        game = VARIANTS[0][1]
        tiers = tuple(
            (
                name,
                tuple(
                    Puzzle(replay(game, puzzle), puzzle.moves_to_win)
                    for puzzle in puzzles.tier(name)
                ),
            )
            for name in TIERS
        )
    except (OSError, ValueError) as error:
        print(f"묘수풀이를 읽지 못했다: {error}", file=sys.stderr)
        return {}
    for _, items in tiers:
        for item in items:
            if theoretical_winner(answers, item.position) is not item.position.player:
                print("묘수풀이가 풀이와 맞지 않는다. 다시 만든다", file=sys.stderr)
                return {}
    return {VARIANTS[0][0]: PuzzleBook(tiers)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pygame 대국 화면")
    parser.add_argument(
        "--levels", type=Path, default=Path("levels"), help="난이도 단계 파일들의 폴더"
    )
    parser.add_argument(
        "--puzzles", type=Path, default=Path("puzzles/nano-gungi.json"), help="묘수풀이 파일"
    )
    parser.add_argument("--solution", type=Path, default=Path("solutions/nano-gungi.pickle"))
    args = parser.parse_args(argv)
    levels = with_search_opponents(level_options(args.levels))
    puzzles = puzzle_books(args.puzzles, args.solution)
    advice = advisors(args.levels)
    run(App(VARIANTS, OPPONENT_NAME, random_opponent, levels, puzzles, advice))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
