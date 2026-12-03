"""모든 게임이 따르는 공통 인터페이스.

`ai/` 가 게임에 대해 아는 것은 이 모듈뿐이다 (ADR-0001). 용어는 `CONTEXT.md` 를 따른다 —
`Game` 은 게임 종류, `Position` 은 한 국면이다.

## 프레임

프레임은 행동 인덱스·좌표·선후가 읽히는 기준이다. **모든 연산은 받은 `Position` 의 프레임에서
답한다.** 원래 국면을 `p`, 정규형을 `c = canonical(p)` 라 하자. `c` 도 온전한 국면이라
`legal_moves`·`legal_action_mask`·`encode`·`apply_move`·`outcome` 을 모두 받는다. `p` 가 선수
차례면 두 프레임의 값은 같고, 후수 차례면 아래처럼 옮겨진다.

| 무엇 | `p` (후수 차례) | `c` |
| --- | --- | --- |
| `player` | 후수 | 선수 |
| `ply` | `p.ply` | 같다 |
| `outcome` | 선수 승 / 후수 승 | 후수 승 / 선수 승 (**뒤바뀐다**). 무승부와 진행 중은 같다 |
| `board_outcome` | `outcome` 과 같은 규칙 | 뒤바뀐다 |
| 행동 인덱스 | `i` | `to_canonical_action_index(p, i)` |
| 좌표·수 | `m` | 옮긴 행동 인덱스의 수. 좌표가 달라질 수 있다 |
| `encode` | 텐서 | 같은 텐서 |
| `board_key` | `p` 의 키 | 다를 수 있다 |

- **승패의 부호**: `outcome(c)` 의 `FIRST_WINS` 는 "`p` 에서 둘 차례인 쪽이 이겼다",
  `SECOND_WINS` 는 "졌다" 다. `p` 의 선수·후수 중 누가 이겼는지는 `outcome(p)` 로 읽는다.
- **수 두기**: 어느 프레임에서 두든 같은 국면에 닿는다. `m` 을 옮긴 수가 `m'` 이면
  `canonical(apply_move(p, m)) == canonical(apply_move(c, m'))` 다.
- **MCTS·신경망에서**: `c` 에 `encode`·`legal_action_mask` 를 쓰면 전부 정규형 프레임이다.
  신경망이 고른 인덱스는 `from_canonical_action_index(p, i)` 로 되돌린 뒤
  `move_from_action_index` 로 수가 된다. 넘기는 것은 `c` 가 아니라 **원래 국면 `p`** 다.

## 잘못된 입력

모두 `ValueError` 다.

- 행동 공간 밖의 인덱스(음수 포함) — 인덱스를 받는 모든 연산.
- 판 밖의 칸이나 게임에 없는 말을 가리키는 `Move` — `action_index`.
- `canonical` 이 돌려준 국면 — `to_canonical_action_index`·`from_canonical_action_index`.
  선수 차례의 국면에서 얻은 것도 마찬가지다.
- 합법수가 아닌 수 — `apply_move`.

잡지 못하는 것: 행동 인덱스에는 프레임 표시가 없어, 이미 옮긴 인덱스를 다시 옮겨도 모른다.
`parse(render(c))` 처럼 새로 만든 국면에는 정규형이었다는 표시가 없다.
"""

from __future__ import annotations

from collections.abc import Hashable
from enum import Enum, auto
from typing import Protocol, TypeVar

import numpy as np
import numpy.typing as npt


class Player(Enum):
    """선수(▲)와 후수(▽). 정규형에서 움직이는 쪽은 항상 `FIRST` 다."""

    FIRST = "▲"
    SECOND = "▽"

    @property
    def opponent(self) -> Player:
        return Player.SECOND if self is Player.FIRST else Player.FIRST


class Outcome(Enum):
    """끝난 대국의 결과. 둘 차례인 쪽이 아니라 선수·후수로 적는다 — 기록이 시점에 안 흔들린다."""

    FIRST_WINS = auto()
    SECOND_WINS = auto()
    DRAW = auto()

    @classmethod
    def win_for(cls, player: Player) -> Outcome:
        return cls.FIRST_WINS if player is Player.FIRST else cls.SECOND_WINS

    @property
    def winner(self) -> Player | None:
        """이긴 쪽, 무승부면 `None`."""
        if self is Outcome.DRAW:
            return None
        return Player.FIRST if self is Outcome.FIRST_WINS else Player.SECOND


class Position(Protocol):
    """한 국면. 불변이고 해시 가능하다. `Game` 프로토콜에 `undo` 가 없는 이유다."""

    @property
    def player(self) -> Player:
        """이 국면에서 둘 차례인 쪽."""
        ...

    @property
    def ply(self) -> int:
        """초기 국면부터 둔 수의 개수. 초기 국면은 0 이다."""
        ...

    def __hash__(self) -> int: ...


class Move(Protocol):
    """한 국면에서 둘 수 있는 하나의 수. 불변이고 해시 가능하다.

    공통으로 요구하는 것은 그것뿐이다 — 칸의 해석과 표기는 게임마다 다르고 `Game` 이 소유한다.
    """

    def __hash__(self) -> int: ...


PositionT = TypeVar("PositionT", bound=Position)
MoveT = TypeVar("MoveT", bound=Move)


class Game(Protocol[PositionT, MoveT]):
    """게임의 규칙 그 자체. 상태를 갖지 않는다."""

    def initial_position(self) -> PositionT:
        """고정된 시작 국면."""
        ...

    def legal_moves(self, position: PositionT) -> tuple[MoveT, ...]:
        """이 국면에서 둘 수 있는 모든 수. 종료 국면에서는 비어 있다.

        순서는 결정적이다 — 같은 국면은 같은 순서를 낸다. 시드를 고정한 대국의 재현이 여기에
        기댄다. 프레임이 다른 두 국면의 순서는 서로 대응하지 않을 수 있다.
        """
        ...

    def apply_move(self, position: PositionT, move: MoveT) -> PositionT:
        """수를 둔 새 `Position`. 합법수가 아니면 `ValueError` 다."""
        ...

    def outcome(self, position: PositionT) -> Outcome | None:
        """끝난 국면의 결과, 아직 진행 중이면 `None`.

        종료 여부와 결과를 한 연산으로 둔다 — 둘로 나누면 서로 어긋날 수 있다.
        """
        ...

    @property
    def action_space_size(self) -> int:
        """정책 머리의 고정 출력 크기. 국면과 무관하다."""
        ...

    def action_index(self, move: MoveT) -> int:
        """`Move` → 행동 인덱스. 국면과 무관한 순수 좌표 변환이다.

        판 밖의 칸을 가리키는 수면 `ValueError` 다.
        """
        ...

    def move_from_action_index(self, index: int) -> MoveT:
        """행동 인덱스 → `Move`. 어떤 수도 가리키지 않는 인덱스면 `ValueError` 다."""
        ...

    def legal_action_mask(self, position: PositionT) -> npt.NDArray[np.bool_]:
        """`(action_space_size,)` 불리언 마스크. 합법수의 행동 인덱스만 True 다."""
        ...

    def canonical(self, position: PositionT) -> PositionT:
        """둘 차례인 쪽이 선수인 것처럼 돌려놓은 국면. 신경망은 이것만 본다 (ADR-0003).

        돌려준 국면에는 정규형이라는 표시가 있고 동등성에 들어간다. 그래서 선수 차례의
        `p` 도 `canonical(p) != p` 다 — 판·차례·`ply` 는 같다. 멱등이라
        `canonical(canonical(p)) == canonical(p)` 다. 정규형에 수를 둔 국면에는 표시가 없다.

        돌려받은 국면의 좌표계가 곧 정규형 좌표계이므로, `legal_moves`·`action_index` 를
        그 국면에 그대로 쓰면 정규형 프레임의 행동 인덱스가 나온다.
        """
        ...

    def to_canonical_action_index(self, position: PositionT, index: int) -> int:
        """`position` 프레임의 행동 인덱스를 정규형 프레임으로 옮긴다.

        행동 공간 안의 인덱스면 합법수가 아니어도 옮긴다. 공간 밖의 인덱스이거나
        `position` 이 `canonical` 이 돌려준 국면이면 `ValueError` 다.
        """
        ...

    def from_canonical_action_index(self, position: PositionT, index: int) -> int:
        """정규형 프레임의 행동 인덱스를 `position` 프레임으로 되돌린다.

        신경망 출력을 실제 수로 되돌리는 쪽이다. `to_canonical_action_index` 의 역이고
        같은 입력을 거절한다. `position` 은 원래 국면이지 그 정규형이 아니다.
        """
        ...

    @property
    def tensor_shape(self) -> tuple[int, int, int]:
        """`encode` 가 돌려주는 `(C, H, W)`. 신경망 입력 크기다."""
        ...

    def encode(self, position: PositionT) -> npt.NDArray[np.float32]:
        """판 → `(C, H, W)` 텐서. 둘 차례인 쪽 시점이라 `encode(p) == encode(canonical(p))` 다.

        경계를 넘는 표현은 `numpy.ndarray` 다 (ADR-0001). torch 변환·배치·디바이스는
        `ai/` 가 맡는다.
        """
        ...

    def board_key(self, position: PositionT) -> Hashable:
        """판 + 차례, 그리고 손패가 있는 게임에서는 양쪽 손패로 만드는 키.

        반복 횟수는 반드시 이 키로 센다 — `Position` 동등성은 경로를 포함한다.
        """
        ...

    def render_move(self, move: MoveT) -> str:
        """수 표기법. 로그와 테스트가 같은 표기를 쓴다."""
        ...

    def parse_move(self, text: str) -> MoveT:
        """`render_move` 의 출력을 다시 `Move` 로 읽는다."""
        ...

    def render(self, position: PositionT) -> str:
        """사람이 읽는 판 표기. fixture 포맷이자 사람 검토 포맷이다."""
        ...

    def parse(self, text: str) -> PositionT:
        """`render` 의 출력을 다시 `Position` 으로 읽는다.

        표기에 없는 것은 돌아오지 않는다. 경로를 들고 다니는 게임에서는 읽은 국면의 경로가
        비어 있어 원래 국면과 다를 수 있다. 판·차례·`ply` 는 같다.
        """
        ...


class BoardOutcomeGame(Game[PositionT, MoveT], Protocol[PositionT, MoveT]):
    """판만으로 끝났는지도 답하는 게임. **선택적** 프로토콜이라 필요한 쪽만 요구한다.

    `board_key` 위에서 상태를 다루는 쪽(상태 세기·solver)은 경로와 `ply` 에 따른 종료를
    섞어 읽으면 안 된다.
    """

    def board_outcome(self, position: PositionT) -> Outcome | None:
        """`board_key`(판 + 차례 + 손패)만으로 정해지는 종료의 결과, 그렇게 끝나지 않았으면 `None`.

        반복·수 제한처럼 경로나 `ply` 가 정하는 종료는 보지 않는다. 그래서 `board_key` 가
        같은 국면은 같은 답을 낸다. `None` 이 아니면 `outcome` 과 같고, `None` 인데
        `outcome` 이 있으면 그것은 무승부다.
        """
        ...
