"""많이 틀린 국면에서 자가 대국을 시작한다 (M9, RGSC 를 간단히 한 것).

RGSC(Tsai 외, ICLR 2026)와 다른 점은 넷이다. 실제로 둔 국면만 모으고 탐색만 한 국면은 모으지
않는다(머리를 더하지 않는다). 보관함은 작업자마다가 아니라 학습하는 프로세스에 하나만 둬서 작업자
수가 결과를 바꾸지 않는다. 보관함에서 시작한 대국도 후보를 낸다. 이미
있는 국면은 다시 넣지 않는다. 그래서 결과를 논문의 Elo 와
비교하지 않는다 (`.scratch/training-methods/issues/02-self-play.md`).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Collection, Hashable, Sequence
from dataclasses import dataclass
from typing import Generic

from ai.self_play import SelfPlayResult
from games.base import Game, MoveT, PositionT


@dataclass(eq=False)
class RegretEntry(Generic[PositionT]):
    """보관함의 국면 하나."""

    position: PositionT
    # 틀린 정도 (`CONTEXT.md`).
    regret: float


class RegretBuffer(Generic[PositionT]):
    """많이 틀린 국면의 보관함 (`CONTEXT.md`). 같은 국면은 하나만 있다."""

    def __init__(self, *, size: int, temperature: float, update: float) -> None:
        self._size = size
        self._temperature = temperature
        self._update = update
        self._entries: list[RegretEntry[PositionT]] = []

    @property
    def entries(self) -> tuple[RegretEntry[PositionT], ...]:
        return tuple(self._entries)

    def add(self, position: PositionT, regret: float) -> None:
        """자리가 있으면 넣는다. 꽉 찼으면 가장 덜 틀린 것보다 클 때만 그것과 바꾼다.

        이미 있는 국면은 넣지 않는다. 그 값은 거기서 시작한 대국이 고친다(`revise`).
        """
        if any(entry.position == position for entry in self._entries):
            return
        entry = RegretEntry(position, regret)
        if len(self._entries) < self._size:
            self._entries.append(entry)
            return
        lowest = min(range(len(self._entries)), key=lambda index: self._entries[index].regret)
        if regret > self._entries[lowest].regret:
            self._entries[lowest] = entry

    def draw(self, rng: random.Random) -> RegretEntry[PositionT]:
        """틀린 정도의 `1 / temperature` 제곱에 비례해 하나 뽑는다. 비었으면 `ValueError` 다."""
        if not self._entries:
            raise ValueError("보관함이 비었다")
        # 가장 큰 값으로 먼저 나눠 낮은 temperature 에서도 넘치지 않게 한다.
        most = max(entry.regret for entry in self._entries)
        if not most:
            return rng.choice(self._entries)
        weights = [(entry.regret / most) ** (1 / self._temperature) for entry in self._entries]
        return rng.choices(self._entries, weights=weights)[0]

    def revise(self, entry: RegretEntry[PositionT], regret: float) -> None:
        """`entry` 에서 시작한 대국의 틀린 정도로 값을 고친다."""
        entry.regret = (1 - self._update) * entry.regret + self._update * regret


class RegretStarts(Generic[PositionT, MoveT]):
    """세대마다 자가 대국의 시작 국면을 고르고, 끝난 대국으로 보관함을 고친다.

    세대마다 대국 순서로 `choose` 를 부르고, 다 두면 그 순서의 결과로 `learn` 을 한 번 부른다.
    `otherwise` 는 보관함을 쓰지 않는 대국의 시작 규칙이고 없으면 초기 국면이다. `board_key` 가
    `excluded` 에 있는 국면은 보관함에 넣지 않는다.
    """

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        buffer: RegretBuffer[PositionT],
        *,
        fraction: float,
        otherwise: Callable[[random.Random], PositionT] | None,
        excluded: Collection[Hashable] = (),
    ) -> None:
        self._game = game
        self._buffer = buffer
        self._fraction = fraction
        self._otherwise = otherwise
        self._excluded = excluded
        # 이번 세대의 대국마다 (시작한 보관함의 국면, 시작 국면). 보관함에서 시작하지 않았으면 앞이,
        # 초기 국면이면 뒤가 `None` 이다.
        self._chosen: list[tuple[RegretEntry[PositionT] | None, PositionT | None]] = []

    def choose(self, rng: random.Random) -> PositionT | None:
        """다음 대국의 시작 국면. `None` 은 초기 국면이다. 보관함이 비었으면 늘 `otherwise` 다."""
        source = None
        if self._buffer.entries and rng.random() < self._fraction:
            source = self._buffer.draw(rng)
            start: PositionT | None = source.position
        else:
            start = None if self._otherwise is None else self._otherwise(rng)
        self._chosen.append((source, start))
        return start

    def learn(self, results: Sequence[SelfPlayResult[PositionT, MoveT]]) -> dict[str, float]:
        """이번 세대의 대국으로 보관함을 고치고 기록을 돌려준다.

        시작한 국면의 값을 모두 고친 뒤에 후보를 넣는다. 그래서 값을 고칠 국면이 먼저 빠지지 않는다.
        """
        chosen, self._chosen = self._chosen, []
        for (source, _), result in zip(chosen, results, strict=True):
            if source is not None:
                self._buffer.revise(source, result.regrets[0])
        for (_, start), result in zip(chosen, results, strict=True):
            self._add_worst(start, result)
        entries = self._buffer.entries
        metrics: dict[str, float] = {
            "regret_buffer/starts": sum(source is not None for source, _ in chosen),
            "regret_buffer/positions": len(entries),
        }
        if entries:
            metrics["regret_buffer/regret_mean"] = sum(e.regret for e in entries) / len(entries)
        return metrics

    def _add_worst(self, start: PositionT | None, result: SelfPlayResult[PositionT, MoveT]) -> None:
        """틀린 정도가 가장 큰 국면(여럿이면 앞선 것)을 후보로 넣는다. 넣지 않을 국면이면 이 대국의
        후보는 없다."""
        game = self._game
        worst = max(result.regrets)
        position = game.initial_position() if start is None else start
        for move in result.episode.moves[: result.regrets.index(worst)]:
            position = game.apply_move(position, move)
        if game.board_key(position) not in self._excluded:
            self._buffer.add(position, worst)
