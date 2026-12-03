"""pygame 대국 화면을 연다.

uv run python -m scripts.play

`levels/<게임>.json`(`scripts.make_levels` 가 만든다)이 있으면 그 판에서 Elo 난이도를 고를 수
있다. 이름은 50 단위로 반올림한 Elo 다. 없으면 상대는 랜덤 AI 하나다.
`puzzles/nano-gungi.json`(`scripts.make_puzzles`)과 풀이가 있으면 나노 군의에서 묘수풀이를 고를 수
있다. 난이도 단계가 있는 판에서는 가장 강한 신경망이 사람 차례에 추천수를 확률로 보여 주고, 양쪽
차례 모두 형세(둘 차례인 쪽의 루트 Q 를 사람 쪽에서 (Q + 1) / 2 로)를 판 아래 막대로 보여 준다.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from ai.random_play import RandomAI
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import MINI_GUNGI, Gungi
from games.nano_gungi import NANO_GUNGI
from ui.app import Advisor, App, OpponentFactory, Puzzle, PuzzleBook, run
from ui.session import Opponent

# 첫 번째가 기본이다.
VARIANTS = (
    ("나노 3x4", Gungi(NANO_GUNGI)),
    ("미니 5x5", Gungi(MINI_GUNGI)),
    ("미들 7x7", Gungi(MIDDLE_GUNGI)),
)


# 난이도 단계를 읽는 게임. 나머지 판에는 학습한 상대가 없다.
LEVEL_GAMES = {VARIANTS[0][0]: "nano-gungi", VARIANTS[1][0]: "mini-gungi"}

OPPONENT_NAME = "랜덤 AI"


def random_opponent(game: Gungi, seed: int) -> Opponent:
    return RandomAI(game, seed).choose


def level_options(
    directory: Path, device: str = "cpu"
) -> dict[str, list[tuple[str, OpponentFactory]]]:
    """저장한 난이도 단계를 화면의 판마다의 선택지로. 파일이 없는 판은 빠진다. 신경망은
    `device` 에서 둔다."""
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
        # 단계 파일은 점수 순이다 (`scripts.make_levels`). 마지막이 맨 위 단계다.
        for level in levels.levels:
            name = level_name(level, top=level is levels.levels[-1])
            options.append((name, opponent_factory(setup, level, device=device)))
        offered[variant] = options
    return offered


def advisors(directory: Path, device: str = "cpu") -> dict[str, Advisor]:
    """난이도 단계의 가장 강한 신경망으로 판마다의 AI 추천수와 형세. 단계 파일이 없는 판은
    빠진다. 신경망은 `device` 에서 둔다."""
    found = {
        variant: path
        for variant, game in LEVEL_GAMES.items()
        if (path := directory / f"{game}.json").is_file()
    }
    if not found:
        return {}
    from scripts.shared.hyperparameters import ADVICE_EVERY, ADVICE_SIMULATIONS
    from scripts.shared.levels import advisor, load_levels
    from scripts.shared.setups import SETUPS

    offered: dict[str, Advisor] = {}
    for variant, path in found.items():
        levels = load_levels(path)
        advise = advisor(
            SETUPS[levels.game],
            levels,
            simulations=ADVICE_SIMULATIONS,
            every=ADVICE_EVERY,
            device=device,
        )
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


def default_device() -> str:
    """CUDA 가 있으면 cuda. torch 는 쓸 때 읽는다."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="pygame 대국 화면")
    parser.add_argument(
        "--levels", type=Path, default=Path("levels"), help="난이도 단계 파일들의 폴더"
    )
    parser.add_argument(
        "--puzzles", type=Path, default=Path("puzzles/nano-gungi.json"), help="묘수풀이 파일"
    )
    parser.add_argument("--solution", type=Path, default=Path("solutions/nano-gungi.pickle"))
    parser.add_argument(
        "--device",
        help="신경망 상대와 추천수를 두는 장치. 기본은 CUDA 가 있으면 cuda, 없으면 cpu "
        "(미니 Gumbel 800번은 한 수에 CPU 11초, GPU 1초, 2026-12-02)",
    )
    args = parser.parse_args(argv)
    device = args.device or default_device()
    levels = level_options(args.levels, device)
    puzzles = puzzle_books(args.puzzles, args.solution)
    advice = advisors(args.levels, device)
    run(App(VARIANTS, OPPONENT_NAME, random_opponent, levels, puzzles, advice))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
