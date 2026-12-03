"""룰 엔진. 변형 설정 하나를 받아 합법수·수 두기·승패를 답한다."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

from engine.geometry import forward
from engine.movement import MOVEMENT
from engine.pieces import Piece, PieceType, Side
from engine.position import Board, Hands, Position, Tower
from engine.variant import VariantConfig

# 엔진 하나가 판과 손패만 보는 답을 기억하는 판 + 차례 + 손패의 상한. 넘으면 모두 잊고 다시 모은다.
# 해시가 겹친 판은 한 칸에 함께 들어 칸 수로 센다.
REMEMBERED_BOARDS = 100_000


@dataclass(frozen=True, slots=True)
class Move:
    """옮기기: 출발 칸, 도착 칸, 쌓기 여부 (ADR-0006). 용어집의 Move 는 놓기까지 합친 `AnyMove` 다.

    맨 위가 적 말인 칸에는 잡기(`stack=False`)와 쌓기(`stack=True`)가 따로 있다.
    """

    source: int
    target: int
    stack: bool = False


@dataclass(frozen=True, slots=True)
class Drop:
    """놓기(新): 손패의 말 종류와 도착 칸 (ADR-0013).

    쌓기 여부는 없다 — 빈칸이면 1단, 내 말 위면 2단으로 정해져 있다.
    """

    kind: PieceType
    target: int


AnyMove = Move | Drop


class EndReason(Enum):
    """대국이 끝난 사유 (ADR-0004)."""

    MARSHAL_CAPTURE = auto()  # 帥 잡기
    NO_LEGAL_MOVES = auto()  # 합법수 없음
    REPETITION = auto()  # 같은 판 반복
    MOVE_LIMIT = auto()  # 수 제한


@dataclass(frozen=True, slots=True)
class Result:
    """끝난 대국의 결과. `winner` 가 `None` 이면 무승부다."""

    winner: Side | None
    reason: EndReason


def blocks_path(mover_tier: int, occupant: Tower) -> bool:
    """`mover_tier` 단의 말이 `occupant` 가 있는 칸을 지나 더 갈 수 없는지.

    점유된 칸은 단수와 무관하게 막는다 (ADR-0002). 그래서 지금은 `mover_tier` 를 보지 않는다 —
    다른 해석과 A/B 할 때 이 술어만 바꾼다.
    """
    return bool(occupant)


# 판과 손패만 보는 답: 끝났으면 결과와 빈 합법수, 아니면 `None` 과 옮기기·놓기.
BoardAnswer = tuple[Result | None, tuple[AnyMove, ...]]

# 한 방향의 길: 가까운 칸부터 (도착 칸, 이동·잡기의 수, 쌓기의 수).
Path = tuple[tuple[int, Move, Move], ...]


@dataclass(frozen=True, slots=True)
class RuleEngine:
    config: VariantConfig
    # 판 + 차례 + 손패의 해시 → 그 해시의 (판, 차례, 손패, 답)들. 같은 판을 되풀이해 묻는 일이
    # 많다. 국면이 들고 있는 해시로 찾아 판 tuple 을 다시 해시하지 않고, 같음은 판과 손패로
    # 확인한다.
    _boards: dict[int, list[tuple[Board, Side, Hands, BoardAnswer]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # (말, 단, 칸) → 그 말이 빈 판에서 뻗는 길들. 처음 쓸 때 만든다.
    _paths: dict[tuple[Piece, int, int], tuple[Path, ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def initial_position(self) -> Position:
        geometry = self.config.geometry
        board: list[Tower] = [()] * geometry.square_count
        for placement in self.config.setup:
            square = geometry.square(placement.column, placement.row)
            board[square] = (Piece(placement.kind, Side.FIRST),)
            board[geometry.rotate(square)] = (Piece(placement.kind, Side.SECOND),)
        hand = self.config.hand
        return Position(board=tuple(board), side=Side.FIRST, ply=0, hands=(hand, hand))

    def result(self, position: Position) -> Result | None:
        """끝난 국면의 결과, 진행 중이면 `None`."""
        return self._evaluate(position)[0]

    def board_result(self, position: Position) -> Result | None:
        """판 + 차례 + 손패만으로 끝난 국면의 결과 (帥 잡기, 합법수 없음), 아니면 `None`.

        반복과 수 제한은 보지 않는다.
        """
        return self._evaluate_board(position)[0]

    def legal_moves(self, position: Position) -> tuple[AnyMove, ...]:
        """둘 수 있는 모든 수. 끝난 국면에서는 비어 있다."""
        return self._evaluate(position)[1]

    def _evaluate(self, position: Position) -> tuple[Result | None, tuple[AnyMove, ...]]:
        """결과와 합법수를 함께 낸다 — 합법수 없음이 종료 사유라 둘을 따로 정할 수 없다.

        승패를 무승부보다 먼저 본다. 마지막 수로 帥 를 잡으면 승리이고, 수 제한에 닿은
        국면이라도 둘 수가 없으면 패배다. 반복과 수 제한에 함께 닿으면 사유는 반복이다.
        """
        result, moves = self._evaluate_board(position)
        if result is not None:
            return result, ()
        # 한도는 지금 나온 것까지 센다.
        if position.earlier_occurrences + 1 >= self.config.repetition_limit:
            return Result(None, EndReason.REPETITION), ()
        if position.ply >= self.config.move_limit:
            return Result(None, EndReason.MOVE_LIMIT), ()
        return None, moves

    def _evaluate_board(self, position: Position) -> BoardAnswer:
        """`_evaluate` 에서 판 + 차례 + 손패만 보는 부분. 끝나지 않았으면 옮기기와 놓기도 함께
        낸다.

        답은 판과 차례와 손패만으로 정해져 기억해 둔다. 경로에 달린 반복과 수 제한은 기억하지
        않는다.
        """
        board, side, hands = position.board, position.side, position.hands
        same_hash = self._boards.get(position.board_key_hash)
        if same_hash is not None:
            for known_board, known_side, known_hands, answer in same_hash:
                if known_side is side and known_board == board and known_hands == hands:
                    return answer
        if same_hash is None and len(self._boards) >= REMEMBERED_BOARDS:
            self._boards.clear()
        answer = self._judge_board(position)
        if same_hash is None:
            self._boards[position.board_key_hash] = [(board, side, hands, answer)]
        else:
            same_hash.append((board, side, hands, answer))
        return answer

    def _judge_board(self, position: Position) -> BoardAnswer:
        alive = {
            piece.owner
            for tower in position.board
            for piece in tower
            if piece.kind is PieceType.MARSHAL
        }
        for side in Side:
            if side not in alive:
                return Result(side.opponent, EndReason.MARSHAL_CAPTURE), ()
        moves = self._moves(position)
        if not moves:
            return Result(position.side.opponent, EndReason.NO_LEGAL_MOVES), ()
        return None, moves

    def _moves(self, position: Position) -> tuple[AnyMove, ...]:
        """종료 규칙을 보지 않고 나오는 수. 옮기기가 먼저이고 놓기가 뒤다."""
        moves: list[AnyMove] = []
        for source, tower in enumerate(position.board):
            if not tower or tower[-1].owner is not position.side:
                continue
            moves.extend(self._piece_moves(position, source))
        if position.hand(position.side):
            moves.extend(self._drops(position))
        return tuple(moves)

    def _drops(self, position: Position) -> list[Drop]:
        """둘 차례인 쪽이 손패를 놓는 수. 종류 순서이고 종류 안에서는 칸 번호 순서다.

        맨 위가 내 말인 칸 중 가장 앞줄까지, 빈칸이나 맨 위가 내 말인 칸에 놓는다. 帥 위와 꽉 찬
        탑에는 못 놓는다. 단수 제약은 없다 (ADR-0013).
        """
        side, board = position.side, position.board
        facing = forward(side)
        rows = [self.config.geometry.column_and_row(square)[1] for square in range(len(board))]
        # 앞으로 갈수록 커지는 줄 번호.
        ahead = [facing * row for row in rows]
        front = max(
            ahead[square] for square, tower in enumerate(board) if tower and tower[-1].owner is side
        )
        targets = [
            square
            for square, tower in enumerate(board)
            if ahead[square] <= front and self._can_drop_on(tower, side)
        ]
        hand = position.hand(side)
        return [
            Drop(kind, target)
            for kind in self.config.hand_kinds
            if kind in hand
            for target in targets
        ]

    def _can_drop_on(self, tower: Tower, side: Side) -> bool:
        if not tower:
            return True
        top = tower[-1]
        return (
            top.owner is side
            and top.kind is not PieceType.MARSHAL
            and len(tower) < self.config.max_tier
        )

    def apply_move(self, position: Position, move: AnyMove) -> Position:
        """수를 둔 새 국면. 합법수가 아니면 `ValueError` 다."""
        if move not in self.legal_moves(position):
            raise ValueError(f"합법수가 아니다: {move}")
        return self.play_known_legal(position, move)

    def play_known_legal(self, position: Position, move: AnyMove) -> Position:
        """합법수인 것을 이미 아는 수를 둔 새 국면. 확인하지 않는다."""
        board = list(position.board)
        if isinstance(move, Drop):
            return self._drop(position, board, move)
        *left_behind, mover = board[move.source]
        below = board[move.target]
        if not move.stack:
            # 이동이나 잡기다. 도착 칸의 적 말은 전부 사라지고 내 말은 남는다.
            below = tuple(piece for piece in below if piece.owner is mover.owner)
        board[move.source] = tuple(left_behind)
        board[move.target] = (*below, mover)
        return Position(
            board=tuple(board),
            side=position.side.opponent,
            ply=position.ply + 1,
            previous=position,
            hands=position.hands,
        )

    def _drop(self, position: Position, board: list[Tower], drop: Drop) -> Position:
        side = position.side
        board[drop.target] = (*board[drop.target], Piece(drop.kind, side))
        hand = list(position.hand(side))
        hand.remove(drop.kind)
        mine, theirs = tuple(hand), position.hand(side.opponent)
        return Position(
            board=tuple(board),
            side=side.opponent,
            ply=position.ply + 1,
            previous=position,
            hands=(mine, theirs) if side is Side.FIRST else (theirs, mine),
        )

    def _piece_moves(self, position: Position, source: int) -> list[Move]:
        """`source` 의 맨 위 말이 두는 수. 아래에 깔린 말은 움직이지 않는다."""
        board = position.board
        tower = board[source]
        mover = tower[-1]
        tier = len(tower)
        key = (mover, tier, source)
        paths = self._paths.get(key)
        if paths is None:
            paths = self._paths[key] = self._paths_of(mover, tier, source)

        moves: list[Move] = []
        for path in paths:
            for target, plain, stacked in path:
                occupant = board[target]
                if not occupant:
                    moves.append(plain)
                    continue
                takes, stacks = self._choices(mover, tier, occupant)
                if takes:
                    moves.append(plain)
                if stacks:
                    moves.append(stacked)
                if blocks_path(tier, occupant):
                    break
        return moves

    def _paths_of(self, mover: Piece, tier: int, source: int) -> tuple[Path, ...]:
        """`source` 의 `tier` 단에 있는 `mover` 가 빈 판에서 뻗는 길들. 사거리 표의 방향마다
        하나이고 가까운 칸부터다. 판에 놓인 말과 상관없어 한 번만 계산한다.
        """
        # 표의 앞은 선수의 앞이다.
        facing = forward(mover.owner)
        geometry = self.config.geometry
        # 판의 긴 변만큼 가면 어느 방향이든 판 밖이다.
        board_span = max(geometry.width, geometry.height)

        column, row = geometry.column_and_row(source)
        paths: list[Path] = []
        for ray in MOVEMENT[mover.kind]:
            reach = ray.reach_at(tier)
            path: list[tuple[int, Move, Move]] = []
            for distance in range(1, (board_span if reach is None else reach) + 1):
                to_column = column + facing * ray.column_step * distance
                to_row = row + facing * ray.row_step * distance
                if not geometry.contains(to_column, to_row):
                    break
                target = geometry.square(to_column, to_row)
                path.append((target, Move(source, target), Move(source, target, stack=True)))
            if path:
                paths.append(tuple(path))
        return tuple(paths)

    def _choices(self, mover: Piece, tier: int, occupant: Tower) -> tuple[bool, bool]:
        """`tier` 단의 `mover` 가 말이 있는 `occupant` 칸에서 고를 수 있는 수 (ADR-0006):
        `(잡기, 쌓기)`.

        아군은 쌓기뿐이고, 적은 잡기와 쌓기 둘 다다.
        """
        # 단수 제약: 자기보다 높은 단의 말은 잡을 수도 쌓을 수도 없다.
        if len(occupant) > tier:
            return False, False
        top = occupant[-1]
        # 帥 위에는 누구도 못 올라가고, 帥 자신도 어디에도 못 올라간다 (帥ツケ 금지).
        stacks = (
            len(occupant) < self.config.max_tier
            and top.kind is not PieceType.MARSHAL
            and mover.kind is not PieceType.MARSHAL
        )
        return top.owner is not mover.owner, stacks
