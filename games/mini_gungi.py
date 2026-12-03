"""`engine/` 을 `games.base.Game` 으로 감싸는 어댑터. 행동 인덱스, 텐서, 텍스트 표기를 소유한다."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Hashable
from dataclasses import dataclass, replace
from typing import final

import numpy as np
import numpy.typing as npt

from engine.geometry import COLUMN_NAMES, BoardGeometry
from engine.pieces import Piece, PieceType, Side
from engine.position import Hand, Hands, Position, Tower
from engine.rules import AnyMove as AnyGungiMove
from engine.rules import Drop as GungiDrop
from engine.rules import EndReason, Result, RuleEngine
from engine.rules import Move as GungiMove
from engine.variant import BASIC_KINDS, Placement, VariantConfig
from games.base import Outcome, Player

__all__ = [
    "BASIC_KINDS",
    "MARSHAL_ONLY",
    "MINI_GUNGI",
    "SINGLE_TIER",
    "AnyGungiMove",
    "BoardGeometry",
    "EndReason",
    "Gungi",
    "GungiDrop",
    "GungiMove",
    "GungiPosition",
    "HandView",
    "PieceType",
    "Placement",
    "TowerView",
    "VariantConfig",
    "is_stack",
]

# 帥 하나씩만 올린 변형. 서로 피하면 반복 규칙이나 수 제한이 대국을 끝낸다.
MARSHAL_ONLY = VariantConfig(
    width=5,
    height=5,
    max_tier=2,
    setup=(Placement(PieceType.MARSHAL, column=2, row=0),),
    move_limit=200,
    repetition_limit=3,
)

# 미니 군의의 기본 설정. 배치·말 개수·종료 규칙은 측정으로 확정했다 (docs/measurement-report.md).
# 2026-11-30 에 帥 앞(c2)에 兵 을 더했다 — 이전 배치는 둘 차례인 쪽의 5수 강제승이었다 (ADR-0011).
MINI_GUNGI = VariantConfig(
    width=5,
    height=5,
    max_tier=2,
    setup=(
        Placement(PieceType.GENERAL, column=1, row=0),
        Placement(PieceType.MARSHAL, column=2, row=0),
        Placement(PieceType.LANCE, column=3, row=0),
        Placement(PieceType.PAWN, column=1, row=1),
        Placement(PieceType.PAWN, column=2, row=1),
        Placement(PieceType.PAWN, column=3, row=1),
    ),
    move_limit=200,
    repetition_limit=3,
)

# 같은 배치에서 쌓기만 뺀 변형.
SINGLE_TIER = replace(MINI_GUNGI, max_tier=1)

EMPTY_CELL = "."
TOWER_SEPARATOR = "/"
SYMBOLS = {
    PieceType.MARSHAL: "帥",
    PieceType.GENERAL: "大",
    PieceType.LANCE: "槍",
    PieceType.PAWN: "兵",
    PieceType.LIEUTENANT_GENERAL: "中",
    PieceType.SAMURAI: "侍",
    PieceType.NINJA: "忍",
    PieceType.MAJOR_GENERAL: "小",
    PieceType.RIDER: "馬",
}
KINDS_BY_SYMBOL = {symbol: kind for kind, symbol in SYMBOLS.items()}
PLAYERS = {Side.FIRST: Player.FIRST, Side.SECOND: Player.SECOND}
SIDES = {player: side for side, player in PLAYERS.items()}

STACK_MARK = "^"
SQUARE_PATTERN = r"([a-z])([1-9][0-9]*)"
MOVE_PATTERN = re.compile(f"{SQUARE_PATTERN}-{SQUARE_PATTERN}({re.escape(STACK_MARK)}?)")
DROP_MARK = "*"
DROP_PATTERN = re.compile(f"(.){re.escape(DROP_MARK)}{SQUARE_PATTERN}")
HAND_LABEL = "손패:"
EMPTY_HAND = "-"

# 텐서 평면 = (내 말, 상대 말) * 말 종류(`VariantConfig.kinds`) * 단. 그 뒤에 손패
# (나, 상대) * 손패 종류, 반복 횟수, 수 진행도가 온다. 평면 번호는 신경망 가중치의 의미이므로
# 순서를 바꾸지 않는다.
PLANE_TIERS = 2

# 화면에 보이는 탑. 아래(1단)부터 (주인, 말 글자) 다.
TowerView = tuple[tuple[Player, str], ...]
# 화면에 보이는 한 편의 손패. 남은 말마다 (종류, 말 글자)다.
HandView = tuple[tuple[PieceType, str], ...]

# 렌더의 열 간격과 첫 열의 중심 (화면 폭 기준, 한자는 두 칸이다).
CELL_PITCH = 8
FIRST_CELL_CENTER = 5


@dataclass(frozen=True)
class GungiPosition:
    """엔진의 국면을 `games.base.Position` 으로 보여준다."""

    engine_position: Position
    # `Gungi.canonical` 이 돌려준 국면인지. 원래 국면의 자리에 정규형을 넘기는 실수를 막는다.
    canonical_view: bool = False

    @property
    def player(self) -> Player:
        return PLAYERS[self.engine_position.side]

    @property
    def ply(self) -> int:
        return self.engine_position.ply


def _outcome(result: Result | None) -> Outcome | None:
    """엔진의 결과를 `games.base` 의 결과로."""
    if result is None:
        return None
    if result.winner is None:
        return Outcome.DRAW
    return Outcome.win_for(PLAYERS[result.winner])


def is_stack(move: AnyGungiMove) -> bool:
    """쌓기(ツケ)인가. 놓기는 쌓기 여부를 고르지 않으므로 아니다."""
    return isinstance(move, GungiMove) and move.stack


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)


def _piece_count(position: GungiPosition) -> int:
    return sum(len(tower) for tower in position.engine_position.board)


@final
class Gungi:
    """변형 설정 하나의 군의."""

    def __init__(self, config: VariantConfig) -> None:
        if config.width > len(COLUMN_NAMES):
            raise ValueError(f"열 표기는 {len(COLUMN_NAMES)} 개까지다: {config.width}")
        if config.max_tier > PLANE_TIERS:
            raise ValueError(f"텐서 평면은 {PLANE_TIERS} 단까지다: {config.max_tier}")
        self._config = config
        self._engine = RuleEngine(config)
        self._geometry = config.geometry
        # 탐색이 수마다 여러 번 묻는 값은 한 번만 계산한다.
        self._squares = config.square_count
        # 쌓기 여부 하나에 해당하는 행동 인덱스의 개수. 출발 칸 * 도착 칸이다.
        self._square_pairs = self._squares**2
        # 행동 인덱스 → 출발·도착 칸을 180° 돌린 행동 인덱스. 쌓기 여부는 그대로다.
        rotate = self._geometry.rotate
        rotated = [
            rotate(source) * self._squares + rotate(target)
            for source in range(self._squares)
            for target in range(self._squares)
        ]
        # 놓기의 첫 행동 인덱스. 종류마다 도착 칸의 수만큼 이어지고, 돌리면 도착 칸만 바뀐다.
        self._first_drop = 2 * self._square_pairs
        rotated_drops = [
            self._first_drop + kind * self._squares + rotate(target)
            for kind in range(len(config.hand_kinds))
            for target in range(self._squares)
        ]
        self._rotated_actions = (
            *rotated,
            *(self._square_pairs + index for index in rotated),
            *rotated_drops,
        )

    @property
    def config(self) -> VariantConfig:
        """변형 설정. `Game` 에는 없다."""
        return self._config

    @property
    def geometry(self) -> BoardGeometry:
        """판의 좌표. 칸 번호는 `GungiMove` 의 `source`·`target` 과 같다. `Game` 에는 없다."""
        return self._geometry

    def initial_position(self) -> GungiPosition:
        return GungiPosition(self._engine.initial_position())

    def render(self, position: GungiPosition) -> str:
        geometry = self._geometry
        width, height = geometry.width, geometry.height
        names = (geometry.column_name(column) for column in range(width))
        header = " " * FIRST_CELL_CENTER + (" " * (CELL_PITCH - 1)).join(names)
        lines = [header]
        for row in reversed(range(height)):
            line = f"{geometry.row_name(row):>2}"
            for column in range(width):
                square = geometry.square(column, row)
                cell = self._render_tower(position.engine_position.board[square])
                # 칸을 열 중심에 맞추되, 넓은 탑끼리도 빈칸 하나는 떨어뜨린다.
                start = FIRST_CELL_CENTER + column * CELL_PITCH - _display_width(cell) // 2
                line += " " * max(1, start - _display_width(line)) + cell
            lines.append(line)
        if self._config.hand:
            hands = position.engine_position.hands
            lines.append(" ".join([HAND_LABEL, *map(self._render_hand, Side, hands)]))
        lines.append(f"차례: {position.player.value}   ply: {position.ply}")
        return "\n".join(lines) + "\n"

    def parse(self, text: str) -> GungiPosition:
        """`render` 의 출력을 읽는다. 텍스트에는 경로가 없어 반복 횟수는 0 이다."""
        geometry = self._geometry
        width, height = geometry.width, geometry.height
        lines = [line for line in text.splitlines() if line.strip()]
        # 열 머리글과 차례 줄, 손패가 있는 변형이면 손패 줄이 더 있다.
        expected = height + 2 + bool(self._config.hand)
        if len(lines) != expected:
            raise ValueError(f"판 표기는 {expected} 줄이어야 한다: {len(lines)} 줄을 받았다")

        header = lines[0].split()
        columns = [geometry.column_name(column) for column in range(width)]
        if header != columns:
            raise ValueError(f"열 머리글이 {columns} 가 아니다: {header}")

        board: list[Tower] = [()] * geometry.square_count
        for row, line in zip(reversed(range(height)), lines[1 : height + 1], strict=True):
            tokens = line.split()
            if tokens[0] != geometry.row_name(row):
                raise ValueError(f"{row + 1} 행을 기대했는데 {tokens[0]!r} 행을 받았다")
            cells = tokens[1:]
            if len(cells) != width:
                raise ValueError(f"{row + 1} 행의 칸이 {width} 개가 아니다: {cells}")
            for column, cell in enumerate(cells):
                board[geometry.square(column, row)] = self._parse_tower(cell)

        for side in Side:
            marshals = sum(
                1 for tower in board for piece in tower if piece == Piece(PieceType.MARSHAL, side)
            )
            if marshals > 1:
                raise ValueError(
                    f"帥 는 한 편에 하나뿐이다: {PLAYERS[side].value} 가 {marshals} 개"
                )

        hands: Hands = ((), ())
        if self._config.hand:
            hands = self._parse_hands(lines[height + 1])
        turn_tokens = lines[-1].split()
        if len(turn_tokens) != 4 or turn_tokens[0] != "차례:" or turn_tokens[2] != "ply:":
            raise ValueError(f"차례 줄이 '차례: ▲   ply: 0' 꼴이 아니다: {lines[-1]!r}")
        ply = int(turn_tokens[3])
        if ply < 0:
            raise ValueError(f"ply 는 0 이상이다: {ply}")
        side = SIDES[Player(turn_tokens[1])]
        # 둘 차례인 쪽의 帥 는 방금 잡혔을 수 있지만, 방금 둔 쪽의 帥 는 반드시 남아 있다.
        mover = side.opponent
        if not any(Piece(PieceType.MARSHAL, mover) in tower for tower in board):
            raise ValueError(f"방금 둔 {PLAYERS[mover].value} 의 帥 가 판에 없다")
        return GungiPosition(Position(board=tuple(board), side=side, ply=ply, hands=hands))

    def _render_hand(self, side: Side, hand: Hand) -> str:
        symbols = "".join(SYMBOLS[kind] for kind in hand)
        return PLAYERS[side].value + (symbols or EMPTY_HAND)

    def _parse_hands(self, line: str) -> Hands:
        label, *texts = line.split()
        if label != HAND_LABEL or len(texts) != len(Side):
            raise ValueError(f"손패 줄이 '손패: ▲小槍 ▽-' 꼴이 아니다: {line!r}")
        first, second = (
            self._parse_hand(text, PLAYERS[side]) for side, text in zip(Side, texts, strict=True)
        )
        return first, second

    def _parse_hand(self, text: str, player: Player) -> Hand:
        owner, symbols = text[:1], text[1:]
        if owner != player.value or not symbols:
            raise ValueError(f"손패가 '{player.value}小槍' 꼴이 아니다: {text!r}")
        kinds = self._config.hand_kinds
        hand: list[PieceType] = []
        for symbol in symbols if symbols != EMPTY_HAND else "":
            kind = KINDS_BY_SYMBOL.get(symbol)
            if kind not in kinds:
                raise ValueError(f"손패에 없는 말이다: {symbol!r}")
            hand.append(kind)
            if hand.count(kind) > self._config.hand.count(kind):
                raise ValueError(f"손패의 {symbol} 이 처음보다 많다: {text!r}")
        return tuple(sorted(hand, key=kinds.index))

    def _render_tower(self, tower: Tower) -> str:
        if not tower:
            return EMPTY_CELL
        return TOWER_SEPARATOR.join(
            PLAYERS[piece.owner].value + SYMBOLS[piece.kind] for piece in reversed(tower)
        )

    def _parse_tower(self, text: str) -> Tower:
        if text == EMPTY_CELL:
            return ()
        names = text.split(TOWER_SEPARATOR)
        if len(names) > self._config.max_tier:
            raise ValueError(f"최대 {self._config.max_tier} 단을 넘는 탑이다: {text!r}")
        pieces: list[Piece] = []
        for name in reversed(names):
            if len(name) != 2 or name[1] not in KINDS_BY_SYMBOL:
                raise ValueError(f"말 표기가 '▲帥' 꼴이 아니다: {name!r}")
            kind = KINDS_BY_SYMBOL[name[1]]
            if kind not in self._config.kinds:
                raise ValueError(f"이 변형에 없는 말이다: {name!r}")
            pieces.append(Piece(kind, SIDES[Player(name[0])]))
        if any(piece.kind is PieceType.MARSHAL for piece in pieces[:-1]):
            raise ValueError(f"帥 위에는 말을 쌓을 수 없다: {text!r}")
        return tuple(pieces)

    def tower(self, position: GungiPosition, square: int) -> TowerView:
        """`square` 칸의 탑을 아래(1단)부터, (주인, 말 글자)로. 화면용이며 `Game` 에는 없다.

        칸 번호는 `geometry` 의 것이다.
        """
        return tuple(
            (PLAYERS[piece.owner], SYMBOLS[piece.kind])
            for piece in position.engine_position.board[square]
        )

    def hand(self, position: GungiPosition, player: Player) -> HandView:
        """`player` 의 손패에 남은 말을 종류 순서로. 화면용이며 `Game` 에는 없다."""
        hand = position.engine_position.hand(SIDES[player])
        return tuple((kind, SYMBOLS[kind]) for kind in hand)

    def piece_moves(self, position: GungiPosition, square: int) -> tuple[GungiMove, ...]:
        """`square` 칸의 맨 위 말이 그 주인의 차례라면 두는 수. 화면이 상대 말의 갈 칸을 보이는
        데 쓰며 `Game` 에는 없다. 상대 말은 판만 같고 차례가 상대인 국면에서 구한다 — 경로가
        없어 반복과 수 제한은 보지 않는다. 빈 칸이면 비어 있다."""
        engine_position = position.engine_position
        tower = engine_position.board[square]
        if not tower:
            return ()
        owner = tower[-1].owner
        if owner is not engine_position.side:
            engine_position = Position(
                board=engine_position.board, side=owner, ply=0, hands=engine_position.hands
            )
        moves = self._engine.legal_moves(engine_position)
        return tuple(
            move for move in moves if isinstance(move, GungiMove) and move.source == square
        )

    def legal_moves(self, position: GungiPosition) -> tuple[AnyGungiMove, ...]:
        return self._engine.legal_moves(position.engine_position)

    def apply_move(self, position: GungiPosition, move: AnyGungiMove) -> GungiPosition:
        return GungiPosition(self._engine.apply_move(position.engine_position, move))

    def play_known_legal(self, position: GungiPosition, move: AnyGungiMove) -> GungiPosition:
        """`apply_move` 와 같고 합법수인지 확인하지 않는다. 다른 곳에서 확인한 수에만 쓰며
        `Game` 에는 없다."""
        return GungiPosition(self._engine.play_known_legal(position.engine_position, move))

    def outcome(self, position: GungiPosition) -> Outcome | None:
        return _outcome(self._engine.result(position.engine_position))

    def board_outcome(self, position: GungiPosition) -> Outcome | None:
        return _outcome(self._engine.board_result(position.engine_position))

    def end_reason(self, position: GungiPosition) -> EndReason | None:
        """끝난 사유. 진행 중이면 `None` 이다. 측정 보고용이며 `Game` 프로토콜에는 없다."""
        result = self._engine.result(position.engine_position)
        return None if result is None else result.reason

    @property
    def action_space_size(self) -> int:
        """옮기기(출발 칸 * 도착 칸 * 쌓기 여부, ADR-0006) 뒤에 놓기(손패 종류 * 도착 칸,
        ADR-0013)가 온다."""
        return len(self._rotated_actions)

    def action_index(self, move: AnyGungiMove) -> int:
        count = self._squares
        if isinstance(move, GungiDrop):
            return self._drop_index(move)
        source, target = move.source, move.target
        if not (0 <= source < count and 0 <= target < count):
            raise ValueError(f"판 밖의 칸을 가리키는 수다: {move}")
        return move.stack * self._square_pairs + source * count + target

    def _drop_index(self, drop: GungiDrop) -> int:
        kinds = self._config.hand_kinds
        if drop.kind not in kinds or not self._geometry.on_board(drop.target):
            raise ValueError(f"손패에 없는 말이나 판 밖의 칸을 가리키는 수다: {drop}")
        return self._first_drop + kinds.index(drop.kind) * self._squares + drop.target

    def move_from_action_index(self, index: int) -> AnyGungiMove:
        self._check_action_index(index)
        if index >= self._first_drop:
            kind, target = divmod(index - self._first_drop, self._squares)
            return GungiDrop(self._config.hand_kinds[kind], target)
        stack, squares = divmod(index, self._square_pairs)
        source, target = divmod(squares, self._squares)
        return GungiMove(source, target, stack=bool(stack))

    def _check_action_index(self, index: int) -> None:
        if not 0 <= index < self.action_space_size:
            raise ValueError(f"행동 공간 밖의 인덱스다: {index}")

    def legal_action_mask(self, position: GungiPosition) -> npt.NDArray[np.bool_]:
        mask = np.zeros(self.action_space_size, dtype=bool)
        for move in self.legal_moves(position):
            mask[self.action_index(move)] = True
        return mask

    def canonical(self, position: GungiPosition) -> GungiPosition:
        if position.canonical_view:
            return position
        engine_position = position.engine_position
        if position.player is Player.SECOND:
            engine_position = engine_position.rotated()
        return GungiPosition(engine_position, canonical_view=True)

    def to_canonical_action_index(self, position: GungiPosition, index: int) -> int:
        if position.canonical_view:
            raise ValueError("정규형이 아니라 원래 국면을 넘겨야 한다")
        self._check_action_index(index)
        if position.player is Player.FIRST:
            return index
        return self._rotated_actions[index]

    def from_canonical_action_index(self, position: GungiPosition, index: int) -> int:
        # 180° 회전은 두 번 하면 제자리라 역변환이 같다.
        return self.to_canonical_action_index(position, index)

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        config = self._config
        planes = 2 * len(config.kinds) * PLANE_TIERS + 2 * len(config.hand_kinds) + 2
        return (planes, config.height, config.width)

    def encode(self, position: GungiPosition) -> npt.NDArray[np.float32]:
        """말 평면 + 손패 + 반복 횟수 + 수 진행도. 미니는 18장, 미들은 44장이다 (ADR-0013).

        손패는 (나, 상대)의 종류마다 남은 개수를 처음 개수로 나눈 것이다. 반복 횟수는 앞선 출현
        횟수를 무승부가 되는 값(`repetition_limit - 1`)으로 나눈 것이고, 수 진행도는
        `ply / move_limit` 이다.
        """
        tensor = np.zeros(self.tensor_shape, dtype=np.float32)
        mover = position.engine_position.side
        # 정규형의 판만 필요하다. `canonical` 은 경로까지 돌리므로 부르지 않고 칸만 옮긴다.
        rotated = position.player is Player.SECOND
        kinds = self._config.kinds
        for square, tower in enumerate(position.engine_position.board):
            if not tower:
                continue
            seen_at = self._geometry.rotate(square) if rotated else square
            column, row = self._geometry.column_and_row(seen_at)
            for tier, piece in enumerate(tower):
                owner = 0 if piece.owner is mover else 1
                kind = kinds.index(piece.kind)
                plane = (owner * len(kinds) + kind) * PLANE_TIERS + tier
                tensor[plane, row, column] = 1.0
        plane = 2 * len(kinds) * PLANE_TIERS
        for owner in (mover, mover.opponent):
            hand = position.engine_position.hand(owner)
            for kind in self._config.hand_kinds:
                tensor[plane] = hand.count(kind) / self._config.hand.count(kind)
                plane += 1
        earlier = position.engine_position.earlier_occurrences
        tensor[-2] = earlier / (self._config.repetition_limit - 1)
        tensor[-1] = position.ply / self._config.move_limit
        return tensor

    def board_key(self, position: GungiPosition) -> Hashable:
        return position.engine_position.board_key

    def render_move(self, move: AnyGungiMove) -> str:
        if isinstance(move, GungiDrop):
            return SYMBOLS[move.kind] + DROP_MARK + self.render_square(move.target)
        squares = f"{self.render_square(move.source)}-{self.render_square(move.target)}"
        return squares + (STACK_MARK if move.stack else "")

    def render_log_move(self, position: GungiPosition, move: AnyGungiMove) -> str:
        """로그에 쓰는 표기. 수 표기에 잡기면 `x` 를 덧붙인다. 합법수가 아니면 `ValueError` 다.

        `parse_move` 는 이 표기를 읽지 않는다.
        """
        after = self.apply_move(position, move)
        # 판의 말이 줄었으면 잡기다. 쌓기는 말을 옮길 뿐이고 놓기는 늘려서 걸리지 않는다.
        captured = _piece_count(after) < _piece_count(position)
        return self.render_move(move) + ("x" if captured else "")

    def parse_move(self, text: str) -> AnyGungiMove:
        drop = DROP_PATTERN.fullmatch(text.strip())
        if drop is not None:
            return self._parse_drop(*drop.groups())
        match = MOVE_PATTERN.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"수 표기가 'b1-c3', 'b1-c3^', '小*c3' 꼴이 아니다: {text!r}")
        source_column, source_row, target_column, target_row, mark = match.groups()
        return GungiMove(
            self._geometry.square_named(source_column + source_row),
            self._geometry.square_named(target_column + target_row),
            stack=mark == STACK_MARK,
        )

    def _parse_drop(self, symbol: str, column: str, row: str) -> GungiDrop:
        kind = KINDS_BY_SYMBOL.get(symbol)
        if kind is None or kind not in self._config.hand_kinds:
            raise ValueError(f"손패에 없는 말이다: {symbol!r}")
        return GungiDrop(kind, self._geometry.square_named(column + row))

    def render_square(self, square: int) -> str:
        """칸 이름. `a1` 꼴이다."""
        return self._geometry.square_name(square)
