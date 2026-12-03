# 컴파일한 모듈의 모양. 뜻은 rust/src/lib.rs 에 적혀 있다.
from typing import Any

from typing_extensions import Buffer

PathNode = tuple[list[int], int, int]

class Rules:
    def __init__(
        self,
        *,
        width: int,
        height: int,
        max_tier: int,
        move_limit: int,
        repetition_limit: int,
        movement: list[list[tuple[int, int, int | None]]],
        marshal: int,
        plane_tiers: int,
    ) -> None: ...
    def evaluate(
        self, path: list[PathNode]
    ) -> tuple[int, tuple[int | None, int] | None, list[tuple[int, int, bool]]]: ...
    def encode(self, path: list[PathNode]) -> bytes: ...
    def apply(self, board: list[int], played: tuple[int, int, bool]) -> list[int]: ...

class Player:
    def __init__(
        self,
        rules: Rules,
        *,
        simulations: int,
        considered: int,
        c_visit: float,
        c_scale: float,
        gumbel_scale: float,
        cache_capacity: int,
    ) -> None: ...
    @property
    def asking(self) -> int: ...
    @property
    def asked(self) -> int: ...
    def start(self, number: int, path: list[PathNode]) -> None: ...
    def run(self) -> int | None: ...
    def feed(self, number: int, noise: Buffer) -> None: ...
    def batch(self, out: Buffer) -> int: ...
    def answer(self, logits: Buffer, values: Buffer) -> None: ...
    def take_finished(self) -> list[tuple[Any, ...]]: ...

def numpy_sum(values: list[float]) -> float: ...
