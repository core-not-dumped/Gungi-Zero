"""한 국면과 그 판."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from engine.geometry import rotate_board
from engine.pieces import Piece, PieceType, Side

# 한 칸에 쌓인 말, 아래(1단)부터 위로. 빈칸은 빈 튜플이다.
Tower = tuple[Piece, ...]
Board = tuple[Tower, ...]

# 한 편의 손패에 남은 말. 변형 설정의 순서다 (`VariantConfig.hand`).
Hand = tuple[PieceType, ...]
# (선수, 후수)의 손패.
Hands = tuple[Hand, Hand]
NO_HANDS: Hands = ((), ())

BoardKey = tuple[Board, Side] | tuple[Board, Side, Hands]
# pickle 에 적는 국면 하나: 판, 차례, `ply`, 그리고 손패가 있으면 손패.
PathNode = tuple[Board, Side, int] | tuple[Board, Side, int, Hands]


@dataclass(frozen=True, slots=True, eq=False)
class Position:
    """판 + 차례 + `ply` + 경로상 국면들 + 양쪽 손패. 전부 동등성과 해시에 들어간다.

    `board` 는 칸 번호 순서다 (`engine.geometry`).

    경로는 `previous` 로 이어지는 연결 리스트다. 새 국면은 이전 국면을 가리키기만 하므로
    복사가 없다. 해시와 반복 횟수는 만들 때 앞선 국면의 값에서 이어 정한다. 동등성은 경로를 걸어
    확인하되 해시가 다르면 바로 다르다 — 재귀하지 않는다.

    경로를 따라 말 수(판의 말 + 손패)는 늘지 않는다. 놓으면 그대로이고 잡기만 말을 없앤다.
    """

    board: Board
    side: Side
    ply: int
    previous: Position | None = field(default=None, repr=False)
    hands: Hands = NO_HANDS
    # 이 판 모양이 경로에 앞서 나온 횟수. 처음이면 0 이다.
    earlier_occurrences: int = field(init=False, repr=False)
    # `hash(board_key)`. 판 + 차례 + 손패로 찾는 쪽이 tuple 을 다시 해시하지 않게 들고 있는다.
    board_key_hash: int = field(init=False, repr=False)
    # 경로 전체의 해시와 말 수(판 + 손패). 만들 때 한 번 정한다.
    _hash: int = field(init=False, repr=False)
    _pieces: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        previous = self.previous
        self._set_hashes(sum(map(len, self.board)) + sum(map(len, self.hands)))
        if previous is not None and previous._pieces < self._pieces:
            raise ValueError("경로를 따라 말 수가 늘 수 없다")
        object.__setattr__(self, "earlier_occurrences", self._find_earlier_occurrences())

    def _set_hashes(self, pieces: int) -> None:
        """해시와 말 수를 채운다. 반복 횟수는 부르는 쪽이 채운다."""
        key_hash = hash(self.board_key)
        previous = self.previous
        set_field = object.__setattr__
        set_field(self, "board_key_hash", key_hash)
        set_field(self, "_pieces", pieces)
        set_field(
            self, "_hash", hash((None if previous is None else previous._hash, self.ply, key_hash))
        )

    def _find_earlier_occurrences(self) -> int:
        """같은 판이 가장 최근에 나온 국면에서 횟수를 이어받는다.

        말 수가 줄어든 곳(잡기) 앞에는 같은 판이 있을 수 없어 거기서 멈춘다.
        """
        board, side, key_hash, pieces = self.board, self.side, self.board_key_hash, self._pieces
        hands = self.hands
        earlier = self.previous
        while earlier is not None and earlier._pieces == pieces:
            same = earlier.board_key_hash == key_hash and earlier.side is side
            if same and earlier.board == board and earlier.hands == hands:
                return earlier.earlier_occurrences + 1
            earlier = earlier.previous
        return 0

    def hand(self, side: Side) -> Hand:
        """`side` 의 손패에 남은 말."""
        return self.hands[side is Side.SECOND]

    def path(self) -> Iterator[Position]:
        """이 국면부터 경로의 첫 국면까지, 새것부터."""
        position: Position | None = self
        while position is not None:
            yield position
            position = position.previous

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Position):
            return NotImplemented
        if self._hash != other._hash:
            return False
        mine: Position | None = self
        theirs: Position | None = other
        # 같은 객체에 닿으면 남은 경로는 공유하는 것이라 더 볼 것이 없다.
        while mine is not theirs:
            if mine is None or theirs is None:
                return False
            if mine._node_key != theirs._node_key:
                return False
            mine, theirs = mine.previous, theirs.previous
        return True

    def __hash__(self) -> int:
        return self._hash

    @property
    def _node_key(self) -> tuple[int, BoardKey]:
        """경로를 뺀 이 국면 하나. 동등성과 해시가 같은 것을 보게 한다."""
        return (self.ply, self.board_key)

    @property
    def board_key(self) -> BoardKey:
        """판 + 차례 + 양쪽 손패. 반복 횟수는 이 키로 센다 (ADR-0013).

        손패가 비었으면 판 + 차례다. 저장한 나노 군의의 풀이가 이 모양의 키를 쓴다.
        """
        if self.hands == NO_HANDS:
            return (self.board, self.side)
        return (self.board, self.side, self.hands)

    def __reduce__(self) -> tuple[object, tuple[tuple[PathNode, ...]]]:
        """경로를 걸어서 pickle 한다. dataclass 의 기본은 `previous` 를 재귀로 따라가 긴 경로에서
        재귀 한도를 넘는다."""
        return (_rebuilt, (tuple(position._path_node for position in self.path()),))

    @property
    def _path_node(self) -> PathNode:
        """pickle 에 적는 국면 하나. 손패가 비었으면 예전 모양 그대로다."""
        node = (self.board, self.side, self.ply)
        return node if self.hands == NO_HANDS else (*node, self.hands)

    def rotated(self) -> Position:
        """판을 180° 돌리고 색과 손패를 바꾼 국면 (`engine.geometry.rotate_board`).

        경로도 함께 돌린다 — 그래야 반복 횟수가 그대로다. 돌려도 같은 판끼리는 같은 판이라
        횟수와 말 수는 원래 국면의 것을 그대로 쓴다.
        """
        oldest, *later = reversed(tuple(self.path()))
        result = oldest._rotated_onto(None)
        for position in later:
            result = position._rotated_onto(result)
        return result

    def _rotated_onto(self, previous: Position | None) -> Position:
        rotated = object.__new__(Position)
        set_field = object.__setattr__
        set_field(rotated, "board", rotate_board(self.board))
        set_field(rotated, "side", self.side.opponent)
        set_field(rotated, "ply", self.ply)
        set_field(rotated, "previous", previous)
        set_field(rotated, "hands", self.hands[::-1])
        rotated._set_hashes(self._pieces)
        set_field(rotated, "earlier_occurrences", self.earlier_occurrences)
        return rotated


def _rebuilt(nodes: tuple[PathNode, ...]) -> Position:
    """`Position.__reduce__` 가 새것부터 늘어놓은 경로를 다시 잇는다."""
    previous: Position | None = None
    for board, side, ply, *hands in reversed(nodes):
        previous = Position(board, side, ply, previous, *hands)
    assert previous is not None, "경로에는 적어도 자기 자신이 있다"
    return previous
