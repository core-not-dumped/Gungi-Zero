"""묘수풀이: 풀이에서 뽑은, 둘 차례인 쪽이 반드시 이기는 판. `scripts.make_puzzles` 가 만들고
대국 화면(`scripts.play`)이 읽는다.

판은 초기 국면부터 둔 수순으로 저장한다. `Position` 은 경로(반복 횟수)를 담아 판 모양만으로는
되살릴 수 없다. 급수는 수의 길이가 아니라 이기는 수를 찾기 어려운 정도(`difficulty`)로 나눈다.
그래서 한 급수 안에서도 이길 때까지 두는 수가 문제마다 다르다.
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from eval.perfect import best_moves
from eval.solver import Solution, Verdict
from games.base import Player

# git 에 넣지 않는다.
PUZZLES_DIR = Path("puzzles")

# 쉬운 것부터. 후보를 어려움 순으로 늘어놓고 같은 수로 나눈다.
TIERS = ("초급", "중급", "고급")
PUZZLES_PER_TIER = 50
PUZZLE_SEED = 0
# 이길 때까지 두는 수가 이보다 적은 판은 넣지 않는다. 한 수 만에 帥 를 잡는 판은 문제가 아니다.
MIN_MOVES_TO_WIN = 2
# 이길 때까지 두는 수마다 어려움을 재 볼 후보의 수. 짧은 판이 훨씬 많아 그대로 뽑으면 거의
# 짧은 판만 나온다.
CANDIDATES_PER_LENGTH = 600
# 어려움이 이보다 낮은 판은 넣지 않는다. 거의 아무 수나 이기는 판이다.
MIN_DIFFICULTY = 1.0


def puzzles_path(game: str, directory: Path = PUZZLES_DIR) -> Path:
    return directory / f"{game}.json"


@dataclass(frozen=True, slots=True)
class Puzzle:
    """`moves` 는 초기 국면부터의 수순(행동 인덱스), `moves_to_win` 은 완벽한 수비를 상대로
    이길 때까지 두는 수, `difficulty` 는 그 수순에서 이기는 수를 찾기 어려운 정도다."""

    tier: str
    moves: tuple[int, ...]
    moves_to_win: int
    difficulty: float


@dataclass(frozen=True, slots=True)
class PuzzleSet:
    game: str
    puzzles: tuple[Puzzle, ...]

    def tier(self, name: str) -> list[Puzzle]:
        return [puzzle for puzzle in self.puzzles if puzzle.tier == name]


def replay(game: Any, puzzle: Puzzle) -> Any:
    """`puzzle` 의 국면. 수순이 이 게임의 합법수가 아니면 `ValueError` 다."""
    position = game.initial_position()
    for index in puzzle.moves:
        move = game.move_from_action_index(index)
        if move not in game.legal_moves(position):
            raise ValueError("묘수풀이의 수순이 이 게임의 합법수가 아니다. 다시 만든다")
        position = game.apply_move(position, move)
    return position


def theoretical_winner(solution: Solution[Any, Any], position: Any) -> Player | None:
    """`position` 의 이론상 승자. 비기면 `None` 이다."""
    verdict = solution.value(position).verdict
    if verdict is Verdict.WIN:
        return position.player
    if verdict is Verdict.LOSS:
        return position.player.opponent
    return None


def winning_moves(solution: Solution[Any, Any], position: Any) -> list[Any]:
    """둘 차례인 쪽이 이기는 판에서 이김을 지키는 수. 빠르든 느리든 모두다."""
    game = solution.game
    mover = position.player
    return [
        move
        for move in game.legal_moves(position)
        if theoretical_winner(solution, game.apply_move(position, move)) is mover
    ]


def winning_lines(solution: Solution[Any, Any]) -> Iterator[tuple[tuple[int, ...], Any, int]]:
    """도달 가능한 상태마다 가장 짧은 수순으로 처음 닿은 국면 가운데, 둘 차례인 쪽이 이기고 모든
    수가 이기지는 않는 판의 `(수순, 국면, 이길 때까지 두는 수)`. 너비 우선이다."""
    game = solution.game
    start = game.initial_position()
    seen = {game.board_key(start)}
    frontier: list[tuple[Any, tuple[int, ...]]] = [(start, ())]
    while frontier:
        following: list[tuple[Any, tuple[int, ...]]] = []
        for position, moves in frontier:
            if game.outcome(position) is not None:
                continue
            legal = game.legal_moves(position)
            value = solution.value(position)
            if (
                value.verdict is Verdict.WIN
                and value.dtm is not None
                and len(winning_moves(solution, position)) < len(legal)
            ):
                yield moves, position, (value.dtm + 1) // 2
            for move in legal:
                child = game.apply_move(position, move)
                key = game.board_key(child)
                if key not in seen:
                    seen.add(key)
                    following.append((child, (*moves, game.action_index(move))))
        frontier = following


def difficulty(solution: Solution[Any, Any], position: Any) -> float:
    """이기는 수를 찾기 어려운 정도. 완벽한 수비를 상대로 가장 빨리 이기는 수순에서, 둘 차례인
    쪽의 차례마다 `log2(합법수 / 이기는 수)` 를 더한다. 아무 수나 이기는 차례는 0, 열 수 중 하나만
    이기는 차례는 약 3.3 이다. 길고 좁은 길일수록 크다."""
    game = solution.game
    mover = position.player
    total = 0.0
    while game.outcome(position) is None:
        if position.player is mover:
            legal = len(game.legal_moves(position))
            total += math.log2(legal / len(winning_moves(solution, position)))
        position = game.apply_move(position, best_moves(solution, position)[0])
    return total


def find_puzzles(
    solution: Solution[Any, Any],
    *,
    per_tier: int = PUZZLES_PER_TIER,
    tiers: Sequence[str] = TIERS,
    candidates_per_length: int = CANDIDATES_PER_LENGTH,
    seed: int = PUZZLE_SEED,
) -> list[Puzzle]:
    """급수마다 `per_tier` 판. 이길 때까지 두는 수마다 후보를 `candidates_per_length` 개까지 시드로
    뽑아 어려움을 재고, 어려움 순으로 늘어놓아 급수 수만큼 같은 크기로 나눈다. 급수마다 그 안에서
    이길 때까지 두는 수가 고루 섞이게 수의 길이를 돌아가며 고른다. 급수 안에서는 쉬운 판이
    앞이다."""
    by_length: dict[int, list[tuple[tuple[int, ...], Any]]] = {}
    for moves, position, moves_to_win in winning_lines(solution):
        if moves_to_win >= MIN_MOVES_TO_WIN:
            by_length.setdefault(moves_to_win, []).append((moves, position))
    rng = random.Random(seed)
    scored: list[Puzzle] = []
    for length in sorted(by_length):
        pool = by_length[length]
        rng.shuffle(pool)
        for moves, position in pool[:candidates_per_length]:
            score = round(difficulty(solution, position), 3)
            if score >= MIN_DIFFICULTY:
                scored.append(Puzzle("", moves, length, score))
    scored.sort(key=lambda puzzle: (puzzle.difficulty, puzzle.moves))
    puzzles: list[Puzzle] = []
    for number, name in enumerate(tiers):
        band = scored[number * len(scored) // len(tiers) : (number + 1) * len(scored) // len(tiers)]
        chosen = _spread_over_lengths(band, per_tier, rng)
        chosen.sort(key=lambda puzzle: (puzzle.difficulty, puzzle.moves))
        puzzles += [Puzzle(name, p.moves, p.moves_to_win, p.difficulty) for p in chosen]
    return puzzles


def _spread_over_lengths(band: Sequence[Puzzle], count: int, rng: random.Random) -> list[Puzzle]:
    """`band` 에서 `count` 판. 이길 때까지 두는 수마다 묶어 섞고 묶음을 돌아가며 하나씩 꺼낸다."""
    groups: dict[int, list[Puzzle]] = {}
    for puzzle in band:
        groups.setdefault(puzzle.moves_to_win, []).append(puzzle)
    for group in groups.values():
        rng.shuffle(group)
    chosen: list[Puzzle] = []
    while len(chosen) < count and any(groups.values()):
        for length in sorted(groups):
            if groups[length] and len(chosen) < count:
                chosen.append(groups[length].pop())
    return chosen


def save_puzzles(puzzles: PuzzleSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(puzzles), ensure_ascii=False), encoding="utf-8")


def load_puzzles(path: Path) -> PuzzleSet:
    """`ValueError` 는 이 형식이 아닌 파일이다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        puzzles = tuple(
            Puzzle(item["tier"], tuple(item["moves"]), item["moves_to_win"], item["difficulty"])
            for item in data["puzzles"]
        )
        return PuzzleSet(data["game"], puzzles)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} 는 묘수풀이 파일이 아니다. 다시 만든다") from error
