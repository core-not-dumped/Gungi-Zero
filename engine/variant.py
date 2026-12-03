"""변형 설정. 나노·미니·미들 군의는 같은 엔진의 서로 다른 설정이다."""

from __future__ import annotations

from dataclasses import dataclass, field

from engine.geometry import BoardGeometry
from engine.pieces import PieceType

# 나노와 미니의 말 목록.
BASIC_KINDS = (PieceType.MARSHAL, PieceType.GENERAL, PieceType.LANCE, PieceType.PAWN)


@dataclass(frozen=True, slots=True)
class Placement:
    """선수의 말 하나를 놓는 자리. `column`·`row` 는 0 부터이고 row 0 이 선수 진영 끝줄이다."""

    kind: PieceType
    column: int
    row: int


@dataclass(frozen=True, slots=True)
class VariantConfig:
    """판 크기, 말 구성, 최대 단, 초기 배치, 수 제한, 반복 한도, 손패.

    `setup` 은 선수의 배치만 적는다. 후수는 그 180° 회전이라 대칭이 아닌 배치는 적을 수조차
    없다 (ADR-0003). 말 종류와 개수도 `setup` 이 정한다 — 따로 적으면 서로 어긋날 수 있다.

    `repetition_limit` 은 같은 판(`board_key`)이 몇 번 나타나면 무승부인지다 (ADR-0004).

    `hand` 는 한 편이 손패로 시작하는 말이다. 같은 종류가 여럿이면 붙여 적고, 종류의 순서를
    게임 어댑터가 행동 인덱스의 순서로 쓴다 (ADR-0013). 비어 있으면 놓기가 없다.

    `kinds` 는 이 변형이 쓰는 말 목록이고 순서를 게임 어댑터가 신경망 입력의 순서로 쓴다
    (ADR-0013). 배치에 없는 말이 있어도 된다 — 나노에는 槍 이 없지만 입력은 미니와 같다.
    """

    width: int
    height: int
    max_tier: int
    setup: tuple[Placement, ...]
    move_limit: int
    repetition_limit: int
    hand: tuple[PieceType, ...] = ()
    kinds: tuple[PieceType, ...] = BASIC_KINDS
    # 손패의 종류. `hand` 에서 정해진다.
    hand_kinds: tuple[PieceType, ...] = field(init=False, repr=False, compare=False)
    # 판 크기에서 정해진다. 따로 받지 않는다.
    geometry: BoardGeometry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.width < 1 or self.height < 1:
            raise ValueError(f"판 크기는 1 이상이다: {self.width}x{self.height}")
        if self.max_tier < 1:
            raise ValueError(f"최대 단은 1 이상이다: {self.max_tier}")
        if self.move_limit < 1:
            raise ValueError(f"수 제한은 1 이상이다: {self.move_limit}")
        if self.repetition_limit < 2:
            raise ValueError(f"반복 한도는 2 이상이다: {self.repetition_limit}")

        geometry = BoardGeometry(self.width, self.height)
        object.__setattr__(self, "geometry", geometry)

        taken: set[int] = set()
        for placement in self.setup:
            if not geometry.contains(placement.column, placement.row):
                raise ValueError(f"판 밖의 배치다: {placement}")
            own = geometry.square(placement.column, placement.row)
            for square in (own, geometry.rotate(own)):
                if square in taken:
                    raise ValueError(f"배치가 (회전한 상대 배치를 포함해) 겹친다: {placement}")
                taken.add(square)

        marshals = sum(1 for placement in self.setup if placement.kind is PieceType.MARSHAL)
        if marshals != 1:
            raise ValueError(f"帥 는 한 편에 정확히 하나다: {marshals} 개")

        if PieceType.MARSHAL in self.hand:
            raise ValueError("帥 는 손패가 될 수 없다")
        # `dict` 는 처음 나온 순서를 지킨다.
        hand_kinds = tuple(dict.fromkeys(self.hand))
        object.__setattr__(self, "hand_kinds", hand_kinds)
        if self.hand != tuple(sorted(self.hand, key=hand_kinds.index)):
            raise ValueError(f"손패의 같은 종류는 붙여 적는다: {self.hand}")
        if len(set(self.kinds)) != len(self.kinds):
            raise ValueError(f"말 목록에 같은 말이 두 번 있다: {self.kinds}")
        used = {placement.kind for placement in self.setup} | set(self.hand)
        if not used <= set(self.kinds):
            raise ValueError(f"말 목록에 없는 말이다: {used - set(self.kinds)}")

    @property
    def square_count(self) -> int:
        return self.geometry.square_count
