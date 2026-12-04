"""Elo 난이도 단계. `scripts.make_levels` 가 만들고 대국 화면(`scripts.play`)이 읽는다.

단계 하나는 저장한 세대와 그 탐색 횟수·1위 대신 그다음 수를 두는 확률, 또는 완벽한 상대(풀이
파일)다.
점수는 `scripts.rate` 와 같은 대진 위의 상대값이다(랜덤 AI 0점).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from ai.checkpoint import load_network
from ai.mcts import MCTS
from eval.elo import PairScore
from eval.openings import forced_result
from eval.perfect import PerfectAI
from scripts.shared.hyperparameters import ADVICE_FORCED_DEPTH, ADVICE_SAFE_MOVES
from scripts.shared.players import (
    checkpoint_search,
    runner_up_player,
)
from scripts.shared.setups import GameSetup
from scripts.shared.solution import load_solution_once

# git 에 넣지 않는다.
LEVELS_DIR = Path("levels")


def levels_path(game: str, directory: Path = LEVELS_DIR) -> Path:
    """게임마다의 난이도 단계 파일."""
    return directory / f"{game}.json"


@dataclass(frozen=True, slots=True)
class Level:
    """`rating` 은 잰 Elo 다. `kind` 가 `"network"` 면 `path` 는 가중치 파일이고, `method`
    (`"puct"`·`"gumbel"`)로 `simulations` 번 탐색해 두되 `runner_up_probability` 의 확률로 1위 수
    대신 2위부터 `1 + runner_ups` 위까지의 수(방문 비율 `min_share` 이상)를 둔다
    (`scripts.shared.players.runner_up_player`). `"perfect"` 면 `path` 는 풀이 파일이고 나머지는
    쓰지 않는다."""

    rating: float
    kind: Literal["network", "perfect"]
    path: str = ""
    simulations: int = 0
    runner_up_probability: float = 0.0
    runner_ups: int = 0
    min_share: float = 0.0
    method: str = "puct"


@dataclass(frozen=True, slots=True)
class LevelSet:
    """한 게임의 난이도 단계들. 점수가 낮은 것부터다."""

    game: str
    levels: tuple[Level, ...]


def rating_against(
    scores: Sequence[PairScore[Any]], fixed: Mapping[Any, float], *, prior_draws: float
) -> float:
    """`scores`(한 참가자가 `player` 인 성적들)에서 그 참가자의 Elo. 상대의 점수는 `fixed` 에
    고정한다 — 새 대진이 이미 잰 점수를 끌고 가지 않는다. `prior_draws` 는 `eval.elo.fit_elo` 와
    같다. 전승이나 전패만 있어 정해지지 않으면 `ValueError` 다."""
    games = [score.wins + score.draws + score.losses + prior_draws for score in scores]
    points = [score.wins + 0.5 * (score.draws + prior_draws) for score in scores]
    if sum(points) in (0, sum(games)):
        raise ValueError("전승이나 전패뿐이라 점수가 정해지지 않는다")
    opponents = [fixed[score.opponent] for score in scores]

    def surplus(rating: float) -> float:
        """실제 승점에서 기대 승점을 뺀 값. `rating` 이 오를수록 준다."""
        expected = sum(
            count / (1 + 10 ** ((opponent - rating) / 400))
            for count, opponent in zip(games, opponents, strict=True)
        )
        return sum(points) - expected

    low, high = min(opponents) - 4000, max(opponents) + 4000
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if surplus(middle) > 0 else (low, middle)
    return (low + high) / 2


def stepped_targets(first: float, step: float, *, top: float) -> list[float]:
    """`first` 부터 `step` 간격의 목표 점수. 마지막 목표와 맨 위 단계(`top`) 사이가 `step` 의
    1.5배보다 크면 하나 더 더한다. 그래서 맨 위가 `first` 보다 반 간격 넘게 높으면 마지막 목표는
    맨 위보다 반 간격에서 한 간격 반 낮다(`capped_targets` 가 맨 위 가까이로 깎는다)."""
    targets = [first]
    while top - targets[-1] > 1.5 * step:
        targets.append(targets[-1] + step)
    return targets


def capped_targets(targets: Sequence[float], top: float, *, margin: float) -> list[float]:
    """맨 위 단계(`top`)보다 `margin` 이상 낮게 깎은 목표 점수. 깎여서 겹치면 하나만 남긴다."""
    return sorted({min(target, top - margin) for target in targets})


def next_probability(measured: Mapping[float, float], target: float) -> float:
    """잰 `{섞는 확률: 점수}` 에서 `target` 점에 맞을 확률을 어림한다. 확률이 클수록 약하다고
    보고, `target` 을 사이에 둔 이웃한 두 확률 사이를 직선으로 잇는다. 모든 점수보다 높으면 가장
    센 것의 확률과 0, 낮으면 가장 약한 것의 확률과 1 의 가운데다."""
    points = sorted(measured.items())
    strongest = max(points, key=lambda point: point[1])
    weakest = min(points, key=lambda point: point[1])
    if target >= strongest[1]:
        return strongest[0] / 2
    if target <= weakest[1]:
        return (weakest[0] + 1) / 2
    for (low_p, low_rating), (high_p, high_rating) in pairwise(points):
        if low_rating >= target >= high_rating and low_rating != high_rating:
            share = (low_rating - target) / (low_rating - high_rating)
            return low_p + share * (high_p - low_p)
    # 점수가 확률 순서대로가 아니다(잡음). 가장 가까운 두 점의 가운데.
    nearest = sorted(points, key=lambda point: abs(point[1] - target))[:2]
    return (nearest[0][0] + nearest[1][0]) / 2


def family_for(curves: Sequence[Mapping[float, float]], target: float, tolerance: float) -> int:
    """`target` 점을 맞출 후보 묶음의 번호. 묶음마다 잰 `{확률: 점수}` 이고 앞의 것을 먼저 쓴다.
    점수 범위(앞뒤로 `tolerance` 를 더한다)에 `target` 이 드는 첫 묶음, 없으면 범위가 가장
    가까운 묶음이다."""

    def gap(curve: Mapping[float, float]) -> float:
        return max(min(curve.values()) - target, target - max(curve.values()), 0.0)

    for number, curve in enumerate(curves):
        if gap(curve) <= tolerance:
            return number
    return min(range(len(curves)), key=lambda number: gap(curves[number]))


def pick_candidate(
    curves: Sequence[Mapping[float, float]], target: float, tolerance: float
) -> tuple[int, float]:
    """`target` 점의 단계로 쓸 `(묶음 번호, 확률)`. 오차 안의 후보가 있는 첫 묶음에서 가장 가까운
    것, 없으면 모든 묶음에서 가장 가까운 것이다."""
    candidates = [
        (number, p, abs(rating - target))
        for number, curve in enumerate(curves)
        for p, rating in curve.items()
    ]
    close = [candidate for candidate in candidates if candidate[2] <= tolerance]
    if close:
        first = min(number for number, _, _ in close)
        close = [candidate for candidate in close if candidate[0] == first]
    number, p, _ = min(close or candidates, key=lambda candidate: candidate[2])
    return number, p


def with_copied_weights(levels: LevelSet, directory: Path) -> LevelSet:
    """단계가 쓰는 가중치 파일을 `directory` 에 복사하고 그 복사본을 가리키게 한다. 원래 학습
    폴더를 지우거나 다시 학습해도 단계가 그대로 남는다. 풀이 파일은 룰을 바꿀 때만 다시 만들므로
    그대로 가리킨다."""
    directory.mkdir(parents=True, exist_ok=True)
    copied = []
    for level in levels.levels:
        if level.kind == "network":
            source = Path(level.path)
            target = directory / source.name
            if source.resolve() != target.resolve():
                shutil.copyfile(source, target)
            level = replace(level, path=str(target))
        copied.append(level)
    return replace(levels, levels=tuple(copied))


def save_levels(levels: LevelSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(levels), ensure_ascii=False, indent=2), encoding="utf-8")


def load_levels(path: Path) -> LevelSet:
    """`ValueError` 는 이 형식이 아닌 파일(옛 형식 포함)이다."""
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        return LevelSet(data["game"], tuple(Level(**level) for level in data["levels"]))
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} 는 난이도 단계 파일이 아니다. 다시 만든다") from error


# 대국 화면의 이름표는 Elo 를 이 단위로 반올림해 적는다. 잰 값의 오차(±20)보다 촘촘히 적지 않는다.
LEVEL_NAME_STEP = 50


def level_name(level: Level, *, top: bool = False) -> str:
    """대국 화면의 선택지 이름: `LEVEL_NAME_STEP` 단위로 반올림한 Elo 만 적는다. 맨 위 단계
    (`top`)는 정확한 Elo 에 "최고단계" 를 붙인다(소유자 결정, 2026-12-02)."""
    if top:
        return f"Elo {level.rating:.0f} (최고단계)"
    return f"Elo {round(level.rating / LEVEL_NAME_STEP) * LEVEL_NAME_STEP}"


def opponent_factory(
    setup: GameSetup, level: Level, *, device: str = "cpu"
) -> Callable[[Any, int], Callable[[Any], Any]]:
    """대국 화면이 쓰는 `(게임, 시드) → 상대`. 가중치나 풀이는 여기서 바로 읽는다."""
    if level.kind == "perfect":
        solution = load_solution_once(setup, Path(level.path))
        return lambda game, seed: PerfectAI(solution, seed).choose
    path = Path(level.path)
    options = {"simulations": level.simulations, "device": device, "method": level.method}
    search = checkpoint_search(setup, path, **options)
    probability = level.runner_up_probability
    width = {"runner_ups": level.runner_ups, "min_share": level.min_share}

    def make(game: Any, seed: int) -> Callable[[Any], Any]:
        player = runner_up_player(search, probability, seed, **width)

        def choose(position: Any) -> Any:
            move = player.choose(position)
            if not _loses_within(game, game.apply_move(position, move), depths=(1,)):
                return move
            # 바로 다음 수에 지는 수다. 방문이 많은 수부터 안 지는 수를 찾고, 없으면 그대로 둔다.
            result = search(position)
            for _, other in sorted(
                zip(result.visits, result.moves, strict=True), key=lambda pair: -pair[0]
            ):
                if not _loses_within(game, game.apply_move(position, other), depths=(1,)):
                    return other
            return move

        return choose

    return make


def without_forced_losses(
    game: Any, position: Any, ranked: Sequence[tuple[Any, float]], known: dict[Any, int]
) -> list[tuple[Any, float]]:
    """`ranked`(방문 비율이 큰 수부터의 `(수, 비율)`)에서 곧 강제로 지는 수를 비율 0 으로 맨 뒤에
    보낸다. 남은 수의 비율은 다시 더해 1 로 맞춘다.

    곧 지는 수는 두면 상대가 `ADVICE_FORCED_DEPTH` 수 안에 강제로 이기는 수다. 모두 그런 수면 바로
    다음 수에 지는 수만 보낸다. 모든 수가 바로 다음 수에 지면 빈 목록이다.

    앞에서부터 확인해 안전한 수 `ADVICE_SAFE_MOVES` 개를 찾으면 멈춘다. 뒤의 수는 확인하지 않은
    채로 둔다. `known` 은 이 국면에서 확인한 것(수 → `_loses_within`)이고 이어 쓴다.
    """
    safe = 0
    for move, _ in ranked:
        if safe == ADVICE_SAFE_MOVES:
            break
        if move not in known:
            known[move] = _loses_within(game, game.apply_move(position, move))
        safe += not known[move]
    lost = {move for move, _ in ranked if known.get(move)}
    if not lost:
        return list(ranked)
    if len(lost) == len(ranked):
        lost = {move for move, _ in ranked if known[move] == 1}
        if len(lost) == len(ranked):
            return []
    kept = [(move, share) for move, share in ranked if move not in lost]
    total = sum(share for _, share in kept)
    # 남은 수를 하나도 방문하지 않았으면 고르게 나눈다.
    shares = [share / total if total else 1 / len(kept) for _, share in kept]
    return [(move, share) for (move, _), share in zip(kept, shares, strict=True)] + [
        (move, 0.0) for move, _ in ranked if move in lost
    ]


def _loses_within(game: Any, after: Any, depths: Sequence[int] = (1, ADVICE_FORCED_DEPTH)) -> int:
    """둔 뒤의 국면 `after` 에서 상대가 강제로 이기는 수의 수: 바로 다음 수면 1, 더 걸리지만
    `ADVICE_FORCED_DEPTH` 안이면 그 값, 아니면 0. `depths` 로 확인할 깊이를 줄일 수 있다."""
    for depth in depths:
        if forced_result(game, after, depth) == 1:
            return depth
    return 0


def advisor(
    setup: GameSetup, levels: LevelSet, *, simulations: int, every: int, device: str = "cpu"
) -> Callable[[Any], Iterator[tuple[list[tuple[Any, float]], float]]] | None:
    """대국 화면의 AI 추천수와 형세: 점수가 가장 높은 신경망 단계의 가중치로 `simulations` 번
    PUCT 탐색하며, 트리 하나를 키우는 동안 `every` 번마다 방문 비율이 큰 수부터의
    `(수, 비율)` 과 루트 Q(둘 차례인 쪽 시점)를 낸다 (`ai.mcts.MCTS.search_progress`). 처음에는
    대충, 갈수록 정확하다. 곧 강제로 지는 수는 추천하지 않고, 모든 수가 바로 다음 수에
    지면 추천수가 빈 목록이다(`without_forced_losses`). 신경망 단계가 없으면 `None` 이다."""
    networks = [level for level in levels.levels if level.kind == "network"]
    if not networks:
        return None
    best = max(networks, key=lambda level: level.rating)
    network = load_network(setup.game, Path(best.path)).to(device).eval()
    search = MCTS(setup.game, network, simulations=simulations, device=device)

    def advise(position: Any) -> Iterator[tuple[list[tuple[Any, float]], float]]:
        known: dict[Any, int] = {}
        for result in search.search_progress(position, every):
            total = sum(result.visits)
            ranked = sorted(
                zip(result.moves, result.visits, strict=True), key=lambda pair: -pair[1]
            )
            shares = [(move, visits / total) for move, visits in ranked]
            yield without_forced_losses(setup.game, position, shares, known), result.value

    return advise
