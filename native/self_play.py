"""군의의 Gumbel 자가 대국을 Rust 로 둔다. `ai.self_play.SelfPlayer` 의 구현이다.

같은 시드·같은 시작 국면·같은 신경망에서 `ai.self_play.play_self_play_episodes` 와 같은 수를 둔다
(ADR-0008, 0012). 규칙·입력 만들기·탐색·답 기억은 Rust 가, 신경망과 Gumbel 노이즈는 Python 이
맡는다.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from ai.batched import EvaluationCache
from ai.network import Network, evaluate_boards
from ai.self_play import (
    NO_EXTRAS,
    SampleExtras,
    SelfPlayConfig,
    SelfPlayResult,
    SparsePolicy,
    Turn,
    finished_episode,
)
from engine.rules import EndReason
from games.base import Game, MoveT, Outcome, Player, PositionT
from games.mini_gungi import AnyGungiMove, Gungi, GungiPosition
from native.rules import check_supported, path_nodes, rust_module, rust_rules

# numpy 의 Gumbel 노이즈를 한 번에 뽑는 개수. 나눠 뽑아도 같은 값이 이어진다.
NOISE_CHUNK = 256

# Rust 가 종료 사유를 세는 순서 (`rust/src/rules.rs`).
END_REASONS = (
    EndReason.MARSHAL_CAPTURE,
    EndReason.NO_LEGAL_MOVES,
    EndReason.REPETITION,
    EndReason.MOVE_LIMIT,
)
_PLAYERS = (Player.FIRST, Player.SECOND)


@dataclass(frozen=True, eq=False)
class PlayedGame:
    """Rust 가 둔 대국 하나. 배열은 수마다 한 줄이다."""

    start: GungiPosition
    actions: list[int]
    outcome: Outcome
    reason: EndReason
    # `(수, C, H, W)` 입력, `(수, 행동)` 합법수 마스크와 정책 타깃.
    boards: npt.NDArray[np.float32]
    legal_masks: npt.NDArray[np.bool_]
    policies: npt.NDArray[np.float32]
    search_values: npt.NDArray[np.float64]
    surprises: npt.NDArray[np.float64]
    root_values: npt.NDArray[np.float64]
    # 수마다, 합법수 순서의 방문 수.
    visits: list[npt.NDArray[np.uint32]]


def check_playable(game: Game[Any, Any], config: SelfPlayConfig) -> None:
    """Rust 로 둘 수 없는 게임(손패가 있는 변형 포함)이나 탐색 방식이면 `ValueError`, 모듈이 없으면
    `RustModuleMissing`."""
    if not isinstance(game, Gungi):
        raise ValueError(f"Rust 자가 대국은 군의만 둔다: {type(game).__name__}")
    if config.gumbel is None:
        raise ValueError("Rust 자가 대국은 Gumbel 만 둔다")
    check_supported(game)
    rust_module()


def play_self_play_episodes(
    game: Game[PositionT, MoveT],
    network: Network,
    config: SelfPlayConfig,
    games: Iterable[tuple[int, PositionT | None]],
    *,
    parallel: int,
    device: torch.device | str = "cpu",
    cache: EvaluationCache | None = None,
    extras: SampleExtras = NO_EXTRAS,
) -> list[SelfPlayResult[PositionT, MoveT]]:
    """`ai.self_play.play_self_play_episodes` 와 같다. `cache` 는 그 크기만 쓰고 물은 수와 평가한
    수를 적는다 — 기억은 Rust 가 이 호출 안에서만 한다."""
    check_playable(game, config)
    assert isinstance(game, Gungi)
    played = play_games(game, network, config, games, parallel=parallel, device=device, cache=cache)
    results: list[Any] = [_episode(game, one, extras) for one in played]
    return results


def play_games(
    game: Gungi,
    network: Network,
    config: SelfPlayConfig,
    games: Iterable[tuple[int, Any]],
    *,
    parallel: int,
    device: torch.device | str = "cpu",
    cache: EvaluationCache | None = None,
) -> list[PlayedGame]:
    """대국을 모두 둔다. 결과는 `games` 의 순서다.

    판을 묶는 순서는 `ai.batched.run_batched` 와 같다.
    """
    check_playable(game, config)
    if parallel < 1:
        raise ValueError(f"함께 두는 판 수는 1 이상이다: {parallel}")
    gumbel = config.gumbel
    assert gumbel is not None
    player = rust_module().Player(
        rust_rules(game),
        simulations=config.simulations,
        considered=gumbel.considered,
        c_visit=gumbel.c_visit,
        c_scale=gumbel.c_scale,
        gumbel_scale=gumbel.gumbel_scale,
        cache_capacity=0 if cache is None else cache.capacity,
    )
    starts: list[GungiPosition] = []
    # 두고 있는 대국마다 노이즈를 뽑는 난수.
    noises: dict[int, np.random.Generator] = {}
    played: dict[int, PlayedGame] = {}
    boards = np.empty((parallel, *game.tensor_shape), dtype=np.float32)
    waiting: Iterator[tuple[int, Any]] = iter(games)
    exhausted = False

    def advance() -> None:
        while (number := player.run()) is not None:
            player.feed(number, noises[number].gumbel(size=NOISE_CHUNK))

    while True:
        while not exhausted and player.asking < parallel:
            task = next(waiting, None)
            if task is None:
                exhausted = True
                break
            seed, start = task
            start = game.initial_position() if start is None else start
            number = len(starts)
            starts.append(start)
            noises[number] = np.random.default_rng(seed)
            player.start(number, path_nodes(start.engine_position))
            advance()
        for finished in player.take_finished():
            number = finished[0]
            del noises[number]
            played[number] = _played_game(game, starts[number], finished)
        if not player.asking:
            break
        count = player.batch(boards)
        logits, values = evaluate_boards(network, boards[:count], device)
        if cache is not None:
            cache.evaluated += count
        player.answer(np.ascontiguousarray(logits), np.ascontiguousarray(values))
        advance()
    if cache is not None:
        cache.asked += player.asked
    return [played[number] for number in range(len(starts))]


def _played_game(game: Gungi, start: GungiPosition, finished: tuple[Any, ...]) -> PlayedGame:
    _, actions, (winner, reason), *arrays = finished
    boards, masks, policies, search_values, surprises, root_values, visits, counts = arrays
    moves, space = len(actions), game.action_space_size
    ends = np.cumsum(np.frombuffer(counts, dtype=np.uint32))
    return PlayedGame(
        start,
        actions,
        Outcome.DRAW if winner is None else Outcome.win_for(_PLAYERS[winner]),
        END_REASONS[reason],
        np.frombuffer(boards, dtype=np.float32).reshape(moves, *game.tensor_shape),
        np.frombuffer(masks, dtype=np.bool_).reshape(moves, space),
        np.frombuffer(policies, dtype=np.float32).reshape(moves, space),
        np.frombuffer(search_values, dtype=np.float64),
        np.frombuffer(surprises, dtype=np.float64),
        np.frombuffer(root_values, dtype=np.float64),
        np.split(np.frombuffer(visits, dtype=np.uint32), ends[:-1]) if moves else [],
    )


def _episode(
    game: Gungi, played: PlayedGame, extras: SampleExtras
) -> SelfPlayResult[GungiPosition, AnyGungiMove]:
    moves = tuple(game.move_from_action_index(index) for index in played.actions)
    # 최종 국면은 경로까지 있어야 해서 수를 다시 둔다. Rust 가 고른 합법수라 다시 확인하지 않는다.
    positions = [played.start]
    for move in moves:
        positions.append(game.play_known_legal(positions[-1], move))
    turns = [
        Turn(
            position,
            board,
            SparsePolicy.over(np.flatnonzero(mask), policy),
            search_value,
            surprise,
        )
        for position, board, mask, policy, search_value, surprise in zip(
            positions[:-1],
            played.boards,
            played.legal_masks,
            played.policies,
            played.search_values.tolist(),
            played.surprises.tolist(),
            strict=True,
        )
    ]
    return finished_episode(game, turns, moves, positions[-1], played.outcome, extras)
