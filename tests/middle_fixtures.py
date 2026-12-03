"""미들 군의의 새 규칙(새 말, 손패 놓기)의 fixture. 테스트와 사람 검토 문서가 함께 쓰는 출처다.

`tests/test_gungi_rules.py` 가 룰 엔진에 대어 보고, `scripts/fixture_review.py` 가
`docs/middle-fixture-review.md` 를 만든다. 고친 뒤에는 문서를 다시 만든다.

모든 fixture 는 `games.middle_gungi.MIDDLE_GUNGI` 설정이다. 미니와 같은 규칙은 `gungi_fixtures` 에
있다. 판·기대 합법수·결과는 엔진의 출력을 옮겨 적어 맞추지 않는다.
"""

from __future__ import annotations

from games.base import Outcome
from tests.gungi_fixtures import Fixture, Section, Then

INITIAL = Section(
    title="초기 배치와 손패",
    rule=(
        "7x7 판에 편마다 帥·大·中·槍 하나와 侍·忍·兵 둘. 손패는 小·槍·馬 하나씩. 후수는 선수의 "
        "180° 회전이다."
    ),
    source="공식 9x9 입문 배치를 줄인 것. 소유자가 정했다",
    fixtures=(
        Fixture(
            name="initial-position",
            checks="시작 판과 선수의 첫 수 68개.",
            board="""\
     a       b       c       d       e       f       g
 7   .      ▽忍     ▽中     ▽帥     ▽大     ▽忍      .
 6  ▽兵      .      ▽侍     ▽槍     ▽侍      .      ▽兵
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2  ▲兵      .      ▲侍     ▲槍     ▲侍      .      ▲兵
 1   .      ▲忍     ▲大     ▲帥     ▲中     ▲忍      .
손패: ▲小槍馬 ▽小槍馬
차례: ▲   ply: 0
""",
            legal=(
                "b1-a2^ b1-c2^ c1-c2^ c1-b1^ c1-b2 c1-d2^ e1-d2^ e1-f2 e1-g3 e1-e2^ e1-f1^ f1-e2^ "
                "f1-g2^ a2-a3 a2-a1 c2-c3 c2-b3 c2-d3 c2-c1^ d2-d3 d2-d4 d2-c3 d2-e3 e2-e3 e2-d3 "
                "e2-f3 e2-e1^ g2-g3 g2-g1 小*a1 小*b1 小*c1 小*e1 小*f1 小*g1 小*a2 小*b2 小*c2 "
                "小*d2 小*e2 小*f2 小*g2 槍*a1 槍*b1 槍*c1 槍*e1 槍*f1 槍*g1 槍*a2 槍*b2 槍*c2 "
                "槍*d2 槍*e2 槍*f2 槍*g2 馬*a1 馬*b1 馬*c1 馬*e1 馬*f1 馬*g1 馬*a2 馬*b2 馬*c2 "
                "馬*d2 馬*e2 馬*f2 馬*g2"
            ),
            note=(
                "첫 수부터 놓을 수 있다. 맨 앞줄이 2행이라 3행에는 못 놓고, 帥 가 있는 d1 에도 못 "
                "놓는다."
            ),
        ),
    ),
)

LIEUTENANT_GENERAL_MOVES = Section(
    title="中 의 이동",
    rule="대각선은 판 끝까지, 직선(상하좌우)은 1칸. 2단이면 직선 2칸.",
    source=("동봉된 「駒の動き 早見表」 사진과 대조 (2026-12-03, .scratch/middle-gungi/spec.md)"),
    fixtures=(
        Fixture(
            name="lieutenant-general-first-tier",
            checks="1단 中 이 갈 수 있는 칸 전부.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲中      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-c5 d4-b6 d4-a7 d4-e5 d4-f6 d4-g7 d4-c3 d4-b2 d4-a1 d4-e3 d4-f2 d4-g1 d4-d5 "
                "d4-d3 d4-c4 d4-e4 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2"
            ),
        ),
        Fixture(
            name="lieutenant-general-second-tier",
            checks="2단 中: 유한한 방향이 한 칸 는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .    ▲中/▲兵    .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-c5 d4-b6 d4-a7 d4-e5 d4-f6 d4-g7 d4-c3 d4-b2 d4-a1 d4-e3 d4-f2 d4-g1 d4-d5 "
                "d4-d6 d4-d3 d4-d2 d4-c4 d4-b4 d4-e4 d4-f4 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2"
            ),
        ),
    ),
)

SAMURAI_MOVES = Section(
    title="侍 의 이동",
    rule="앞, 앞 대각선, 뒤 1칸. 2단이면 2칸.",
    source=("동봉된 「駒の動き 早見表」 사진과 대조 (2026-12-03, .scratch/middle-gungi/spec.md)"),
    fixtures=(
        Fixture(
            name="samurai-first-tier",
            checks="1단 侍 이 갈 수 있는 칸 전부.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲侍      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal="d4-d5 d4-c5 d4-e5 d4-d3 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2",
        ),
        Fixture(
            name="samurai-second-tier",
            checks="2단 侍: 유한한 방향이 한 칸 는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .    ▲侍/▲兵    .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=("d4-d5 d4-d6 d4-c5 d4-b6 d4-e5 d4-f6 d4-d3 d4-d2 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2"),
        ),
        Fixture(
            name="samurai-second-player",
            checks="후수의 앞은 1 행 쪽이다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▽侍      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▽   ply: 11
""",
            legal="d4-d3 d4-c3 d4-e3 d4-d5 f7-g7 f7-e7 f7-g6 f7-f6 f7-e6",
        ),
    ),
)

NINJA_MOVES = Section(
    title="忍 의 이동",
    rule="대각선 2칸까지. 2단이면 3칸. 말에 막히면 멈춘다.",
    source=("동봉된 「駒の動き 早見表」 사진과 대조 (2026-12-03, .scratch/middle-gungi/spec.md)"),
    fixtures=(
        Fixture(
            name="ninja-first-tier",
            checks="1단 忍 이 갈 수 있는 칸 전부.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲忍      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=("d4-c5 d4-b6 d4-e5 d4-f6 d4-c3 d4-b2 d4-e3 d4-f2 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2"),
        ),
        Fixture(
            name="ninja-second-tier",
            checks="2단 忍: 유한한 방향이 한 칸 는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .    ▲忍/▲兵    .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-c5 d4-b6 d4-a7 d4-e5 d4-f6 d4-g7 d4-c3 d4-b2 d4-a1 d4-e3 d4-f2 d4-g1 b1-a1 "
                "b1-c1 b1-a2 b1-b2 b1-c2"
            ),
        ),
        Fixture(
            name="ninja-blocked",
            checks="忍 은 뛰어넘지 않는다. 바로 옆 대각선의 말에서 멈춘다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .      ▽兵      .      ▲兵      .       .
 4   .       .       .      ▲忍      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-c5 d4-c5^ d4-e5^ d4-c3 d4-b2 d4-e3 d4-f2 e5-e6 e5-e4 b1-a1 b1-c1 b1-a2 b1-b2 "
                "b1-c2"
            ),
            note="b6 과 f6 에는 못 간다.",
        ),
    ),
)

MAJOR_GENERAL_MOVES = Section(
    title="小 의 이동",
    rule="뒤 대각선을 뺀 6방향 1칸. 2단이면 2칸.",
    source=("동봉된 「駒の動き 早見表」 사진과 대조 (2026-12-03, .scratch/middle-gungi/spec.md)"),
    fixtures=(
        Fixture(
            name="major-general-first-tier",
            checks="1단 小 이 갈 수 있는 칸 전부.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲小      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal="d4-d5 d4-d3 d4-c4 d4-e4 d4-c5 d4-e5 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2",
        ),
        Fixture(
            name="major-general-second-tier",
            checks="2단 小: 유한한 방향이 한 칸 는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .    ▲小/▲兵    .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-d5 d4-d6 d4-d3 d4-d2 d4-c4 d4-b4 d4-e4 d4-f4 d4-c5 d4-b6 d4-e5 d4-f6 b1-a1 "
                "b1-c1 b1-a2 b1-b2 b1-c2"
            ),
        ),
        Fixture(
            name="major-general-second-player",
            checks="후수의 뒤 대각선은 7 행 쪽이다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▽小      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▽   ply: 11
""",
            legal="d4-d3 d4-d5 d4-c4 d4-e4 d4-c3 d4-e3 f7-g7 f7-e7 f7-g6 f7-f6 f7-e6",
        ),
    ),
)

RIDER_MOVES = Section(
    title="馬 의 이동",
    rule="앞뒤 2칸까지, 옆 1칸. 2단이면 앞뒤 3칸, 옆 2칸. 말에 막히면 멈춘다.",
    source=("동봉된 「駒の動き 早見表」 사진과 대조 (2026-12-03, .scratch/middle-gungi/spec.md)"),
    fixtures=(
        Fixture(
            name="rider-first-tier",
            checks="1단 馬 이 갈 수 있는 칸 전부.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲馬      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal="d4-d5 d4-d6 d4-d3 d4-d2 d4-c4 d4-e4 b1-a1 b1-c1 b1-a2 b1-b2 b1-c2",
        ),
        Fixture(
            name="rider-second-tier",
            checks="2단 馬: 유한한 방향이 한 칸 는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .    ▲馬/▲兵    .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d4-d5 d4-d6 d4-d7 d4-d3 d4-d2 d4-d1 d4-c4 d4-b4 d4-e4 d4-f4 b1-a1 b1-c1 b1-a2 "
                "b1-b2 b1-c2"
            ),
        ),
        Fixture(
            name="rider-blocked",
            checks="馬 은 뛰어넘지 않는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▲兵      .       .       .
 4   .       .       .      ▲馬      .       .       .
 3   .       .       .      ▽兵      .       .       .
 2   .       .       .       .       .       .       .
 1   .      ▲帥      .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
            legal=("d4-d5^ d4-d3 d4-d3^ d4-c4 d4-e4 d5-d6 d5-d4^ b1-a1 b1-c1 b1-a2 b1-b2 b1-c2"),
            note="d6 과 d2 에는 못 간다.",
        ),
    ),
)

DROP_ROWS = Section(
    title="놓을 수 있는 줄",
    rule="맨 위가 내 말인 칸 중 가장 앞줄까지만 놓는다. 帥 와 2단 탑의 맨 위도 센다.",
    source=(
        "맨 위의 말이 기준이고 깔린 말은 세지 않는 것은 공식 Q&A. 帥 를 세는 것은 거기서 한 해석 "
        "(소유자 확정, 2026-12-03)"
    ),
    fixtures=(
        Fixture(
            name="drop-up-to-the-front-row",
            checks="맨 앞의 ▲兵 이 있는 3행까지 놓는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .      ▲兵      .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d1-c1 d1-e1 d1-c2 d1-d2 d1-e2 b3-b4 b3-b2 小*a1 小*b1 小*c1 小*e1 小*f1 小*g1 "
                "小*a2 小*b2 小*c2 小*d2 小*e2 小*f2 小*g2 小*a3 小*b3 小*c3 小*d3 小*e3 小*f3 "
                "小*g3"
            ),
            note="b3 에 놓으면 ▲兵 위에 쌓는다.",
        ),
        Fixture(
            name="second-player-drops-from-its-own-side",
            checks="후수의 앞은 1행 쪽이라 5행까지 놓는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .      ▽兵      .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲- ▽小
차례: ▽   ply: 11
""",
            legal=(
                "d7-c7 d7-e7 d7-c6 d7-d6 d7-e6 f5-f4 f5-f6 小*a5 小*b5 小*c5 小*d5 小*e5 小*f5 "
                "小*g5 小*a6 小*b6 小*c6 小*d6 小*e6 小*f6 小*g6 小*a7 小*b7 小*c7 小*e7 小*f7 "
                "小*g7"
            ),
        ),
        Fixture(
            name="marshal-alone-in-front",
            checks="帥 만 앞으로 나가면 帥 의 줄까지 놓는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .      ▲帥      .       .       .
 2   .       .       .       .       .       .       .
 1  ▲兵      .       .       .       .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d3-c2 d3-d2 d3-e2 d3-c3 d3-e3 d3-c4 d3-d4 d3-e4 a1-a2 小*a1 小*b1 小*c1 小*d1 "
                "小*e1 小*f1 小*g1 小*a2 小*b2 小*c2 小*d2 小*e2 小*f2 小*g2 小*a3 小*b3 小*c3 "
                "小*e3 小*f3 小*g3"
            ),
        ),
        Fixture(
            name="my-buried-piece-does-not-count",
            checks="적 말 아래에 깔린 c5 의 ▲兵 은 앞줄로 세지 않는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .    ▽兵/▲兵    .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 10
""",
            legal="d1-c1 d1-e1 d1-c2 d1-d2 d1-e2 小*a1 小*b1 小*c1 小*e1 小*f1 小*g1",
            note="앞줄은 帥 의 1행이다.",
        ),
        Fixture(
            name="tower-on-an-enemy-counts",
            checks="적 말을 깔고 선 b2 의 ▲兵 은 앞줄로 센다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .    ▲兵/▽侍    .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "d1-c1 d1-e1 d1-c2 d1-d2 d1-e2 b2-b3 b2-b4 b2-b1 小*a1 小*b1 小*c1 小*e1 小*f1 "
                "小*g1 小*a2 小*c2 小*d2 小*e2 小*f2 小*g2"
            ),
            note="b2 는 2단이 꽉 차서 앞줄이지만 놓을 수 없다.",
        ),
    ),
)

DROP_SQUARES = Section(
    title="놓을 수 있는 칸",
    rule=("빈칸이나, 맨 위가 내 말인 칸에 놓는다. 상대 말 위, 帥 위, 2단 탑 위에는 못 놓는다."),
    source="공식 Q&A. 2단 제한은 2차 자료",
    fixtures=(
        Fixture(
            name="drop-squares",
            checks="빈칸과 1단의 내 말 위에만 놓는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥     ▲兵   ▲侍/▲兵   ▽兵   ▽侍/▽兵 ▽兵/▲兵    .
손패: ▲馬 ▽-
차례: ▲   ply: 10
""",
            legal="a1-a2 a1-b2 b1-b2 c1-c2 c1-c3 c1-b2 c1-a3 c1-d2 c1-e3 馬*b1 馬*g1",
            note=(
                "c1 은 2단이 꽉 찼고, d1·e1 은 상대 말이다. f1 은 아래가 내 말이어도 맨 위가 상대 "
                "말이다."
            ),
        ),
        Fixture(
            name="enemy-under-my-tower",
            checks="적 말이 깔린 내 탑은 2단이 꽉 차서 놓을 수 없다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥   ▲兵/▽侍    .       .       .       .       .
손패: ▲馬 ▽-
차례: ▲   ply: 10
""",
            legal="a1-a2 a1-b2 b1-b2 b1-b3 馬*c1 馬*d1 馬*e1 馬*f1 馬*g1",
        ),
    ),
)

DROP_STACK = Section(
    title="놓아 쌓기",
    rule=(
        "내 1단 말 위에 놓으면 2단이 된다. 놓기에는 단수 제약이 없다. 놓아도 판의 말은 사라지지 "
        "않는다."
    ),
    source=(
        "공식 Q&A(상급 규칙의 질문). 입문에서도 되는 것은 패미통의 입문편 체험기 (소유자 확정, "
        "2026-12-03)"
    ),
    fixtures=(
        Fixture(
            name="drop-onto-my-piece",
            checks="▲兵 위에 馬 을 놓으면 바로 2단 馬 이다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .      ▲兵      .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲馬 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "a1-b1 a1-a2 a1-b2 d2-d3 d2-d1 馬*b1 馬*c1 馬*d1 馬*e1 馬*f1 馬*g1 馬*a2 馬*b2 "
                "馬*c2 馬*d2 馬*e2 馬*f2 馬*g2"
            ),
            then=(
                Then(
                    moves="馬*d2",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .    ▲馬/▲兵    .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲- ▽-
차례: ▽   ply: 11
""",
                    legal="g7-f7 g7-g6 g7-f6",
                ),
                Then(
                    moves="馬*d2 g7-g6",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .      ▽帥
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .    ▲馬/▲兵    .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 12
""",
                    legal=("a1-b1 a1-a2 a1-b2 d2-d3 d2-d4 d2-d5 d2-d1 d2-c2 d2-b2 d2-e2 d2-f2"),
                    note="2단 馬 이라 앞 3칸, 옆 2칸이다.",
                ),
            ),
        ),
    ),
)

DROP_ATTACK = Section(
    title="놓기에 다른 제한은 없다",
    rule=("첫 수부터 놓을 수 있고, 놓자마자 상대 帥 를 노리거나 피할 곳이 없게 만들어도 된다."),
    source=(
        "소유자 결정 (2026-12-03). 공식 Q&A 에는 제한이 나오지 않고 설명서 본문은 확인하지 못했다"
    ),
    fixtures=(
        Fixture(
            name="drop-that-attacks-the-marshal",
            checks="▽帥 바로 앞에 馬 을 놓는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2  ▲帥      .       .       .       .       .      ▽帥
 1   .       .       .       .       .       .       .
손패: ▲馬 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "a2-a1 a2-b1 a2-b2 a2-a3 a2-b3 馬*a1 馬*b1 馬*c1 馬*d1 馬*e1 馬*f1 馬*g1 馬*b2 "
                "馬*c2 馬*d2 馬*e2 馬*f2"
            ),
            then=(
                Then(
                    moves="馬*g1",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2  ▲帥      .       .       .       .       .      ▽帥
 1   .       .       .       .       .       .      ▲馬
손패: ▲- ▽-
차례: ▽   ply: 11
""",
                    legal="g2-f1 g2-g1 g2-f2 g2-f3 g2-g3",
                    note=(
                        "다음 수에 g1-g2 로 帥 를 잡을 수 있다. ▽帥 는 피하거나 g1 의 馬 을 잡는다."
                    ),
                ),
            ),
        ),
        Fixture(
            name="drop-that-leaves-no-escape",
            checks="놓아서 ▽帥 가 어떻게 해도 잡히게 만든다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .      ▲大      .       .
 1  ▲帥      .       .       .       .       .      ▽帥
손패: ▲馬 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "a1-b1 a1-a2 a1-b2 e2-e3 e2-e4 e2-e5 e2-e6 e2-e7 e2-e1 e2-d2 e2-c2 e2-b2 e2-a2 "
                "e2-f2 e2-g2 e2-d3 e2-f3 e2-d1 e2-f1 馬*b1 馬*c1 馬*d1 馬*e1 馬*f1 馬*a2 馬*b2 "
                "馬*c2 馬*d2 馬*e2 馬*f2 馬*g2"
            ),
            then=(
                Then(
                    moves="馬*g2",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .      ▲大      .      ▲馬
 1  ▲帥      .       .       .       .       .      ▽帥
손패: ▲- ▽-
차례: ▽   ply: 11
""",
                    legal="g1-f1 g1-f2 g1-g2",
                    note="세 수 모두 다음에 e2 의 大 에게 잡힌다. 이런 놓기도 둘 수 있다.",
                ),
                Then(
                    moves="馬*g2 g1-g2 e2-g2",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .      ▲大
 1  ▲帥      .       .       .       .       .       .
손패: ▲- ▽-
차례: ▽   ply: 13
""",
                    outcome=Outcome.FIRST_WINS,
                ),
            ),
        ),
    ),
)

HAND = Section(
    title="손패",
    rule="놓은 말만 손패에서 빠진다. 잡은 말은 손패가 되지 않는다.",
    source="2차 자료",
    fixtures=(
        Fixture(
            name="captured-piece-is-gone",
            checks="잡은 馬 은 손패로 들어오지 않는다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▽馬      .       .       .
 3   .       .       .      ▲槍      .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲小 ▽小
차례: ▲   ply: 10
""",
            legal=(
                "a1-b1 a1-a2 a1-b2 d3-d4 d3-d4^ d3-c4 d3-e4 d3-d2 小*b1 小*c1 小*d1 小*e1 小*f1 "
                "小*g1 小*a2 小*b2 小*c2 小*d2 小*e2 小*f2 小*g2 小*a3 小*b3 小*c3 小*d3 小*e3 "
                "小*f3 小*g3"
            ),
            then=(
                Then(
                    moves="d3-d4",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .      ▲槍      .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲小 ▽小
차례: ▽   ply: 11
""",
                ),
            ),
        ),
        Fixture(
            name="used-kind-cannot-be-dropped",
            checks="小 를 놓으면 그 뒤로는 馬 만 놓을 수 있다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲小馬 ▽-
차례: ▲   ply: 10
""",
            legal=(
                "a1-b1 a1-a2 a1-b2 小*b1 小*c1 小*d1 小*e1 小*f1 小*g1 馬*b1 馬*c1 馬*d1 馬*e1 "
                "馬*f1 馬*g1"
            ),
            then=(
                Then(
                    moves="小*g1 g7-f7",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽帥      .
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .      ▲小
손패: ▲馬 ▽-
차례: ▲   ply: 12
""",
                    legal=(
                        "a1-b1 a1-a2 a1-b2 g1-g2 g1-f1 g1-f2 馬*b1 馬*c1 馬*d1 馬*e1 馬*f1 馬*g1"
                    ),
                ),
            ),
        ),
    ),
)

NO_LEGAL_MOVE = Section(
    title="옮기기와 놓기가 모두 없을 때만 진다",
    rule="움직일 말이 없어도 놓을 수 있으면 지지 않는다.",
    source="발명 (ADR-0004). 소유자가 놓기까지 보기로 했다",
    fixtures=(
        Fixture(
            name="stuck-but-can-drop",
            checks="움직일 수 없지만 1행에 놓을 수 있다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2 ▽兵/▲兵 ▽槍/▲槍   .       .       .       .       .
 1  ▲帥   ▽兵/▲兵    .       .       .       .       .
손패: ▲馬 ▽-
차례: ▲   ply: 30
""",
            legal="馬*c1 馬*d1 馬*e1 馬*f1 馬*g1",
        ),
        Fixture(
            name="stuck-without-a-hand",
            checks="같은 판에 손패가 없으면 진다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2 ▽兵/▲兵 ▽槍/▲槍   .       .       .       .       .
 1  ▲帥   ▽兵/▲兵    .       .       .       .       .
손패: ▲- ▽馬
차례: ▲   ply: 30
""",
            legal="",
            outcome=Outcome.SECOND_WINS,
            note="▽ 의 손패는 상관없다.",
        ),
        Fixture(
            name="stuck-with-nowhere-to-drop",
            checks="손패가 있어도 놓을 칸이 없으면 진다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2 ▽兵/▲兵 ▽槍/▲槍   .       .       .       .       .
 1  ▲帥   ▽兵/▲兵   ▽兵     ▽兵     ▽兵     ▽兵     ▽兵
손패: ▲馬 ▽-
차례: ▲   ply: 30
""",
            legal="",
            outcome=Outcome.SECOND_WINS,
        ),
    ),
)

REPETITION = Section(
    title="손패까지 같아야 같은 국면이다",
    rule="판, 차례, 양쪽 손패가 모두 같은 국면이 세 번째 나타나면 무승부다.",
    source="소유자 결정 (ADR-0013)",
    fixtures=(
        Fixture(
            name="hand-makes-a-different-position",
            checks="놓은 小 가 잡혀 판이 처음과 같아져도 손패가 달라 같은 국면이 아니다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▽槍      .       .       .
 4   .       .       .       .       .       .       .
 3  ▲兵      .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲小 ▽-
차례: ▲   ply: 0
""",
            legal=(
                "a3-a4 a3-a2 d1-c1 d1-e1 d1-c2 d1-d2 d1-e2 小*a1 小*b1 小*c1 小*e1 小*f1 小*g1 "
                "小*a2 小*b2 小*c2 小*d2 小*e2 小*f2 小*g2 小*a3 小*b3 小*c3 小*d3 小*e3 小*f3 "
                "小*g3"
            ),
            then=(
                Then(
                    moves="小*d3 d5-d3 a3-a2 d3-d2 a2-a3 d2-d3 a3-a4 d3-d4 a4-a3 d4-d5",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▽槍      .       .       .
 4   .       .       .       .       .       .       .
 3  ▲兵      .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲- ▽-
차례: ▲   ply: 10
""",
                    legal="a3-a4 a3-a2 d1-c1 d1-e1 d1-c2 d1-d2 d1-e2",
                    note="판은 처음과 같다. 손패가 달라 처음 나온 국면이다.",
                ),
                Then(
                    moves=(
                        "小*d3 d5-d3 a3-a2 d3-d2 a2-a3 d2-d3 a3-a4 d3-d4 a4-a3 d4-d5 d1-c1 d7-c7 "
                        "c1-d1 c7-d7"
                    ),
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▽槍      .       .       .
 4   .       .       .       .       .       .       .
 3  ▲兵      .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲- ▽-
차례: ▲   ply: 14
""",
                    legal="a3-a4 a3-a2 d1-c1 d1-e1 d1-c2 d1-d2 d1-e2",
                    note="같은 판은 세 번째지만 같은 국면은 두 번째다.",
                ),
                Then(
                    moves=(
                        "小*d3 d5-d3 a3-a2 d3-d2 a2-a3 d2-d3 a3-a4 d3-d4 a4-a3 d4-d5 d1-c1 d7-c7 "
                        "c1-d1 c7-d7 d1-c1 d7-c7 c1-d1 c7-d7"
                    ),
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .      ▽帥      .       .       .
 6   .       .       .       .       .       .       .
 5   .       .       .      ▽槍      .       .       .
 4   .       .       .       .       .       .       .
 3  ▲兵      .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1   .       .       .      ▲帥      .       .       .
손패: ▲- ▽-
차례: ▲   ply: 18
""",
                    outcome=Outcome.DRAW,
                    note="같은 국면이 세 번째다.",
                ),
            ),
        ),
    ),
)

MOVE_LIMIT = Section(
    title="300수 무승부",
    rule="300 번째 수까지 승부가 나지 않으면 무승부다.",
    source="소유자 결정",
    fixtures=(
        Fixture(
            name="move-limit",
            checks="299 수까지는 진행 중이고 300 번째 수가 놓기여도 끝난다.",
            board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .       .      ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲- ▽馬
차례: ▽   ply: 299
""",
            legal="g7-f7 g7-g6 g7-f6 馬*a7 馬*b7 馬*c7 馬*d7 馬*e7 馬*f7",
            then=(
                Then(
                    moves="馬*f7",
                    board="""\
     a       b       c       d       e       f       g
 7   .       .       .       .       .      ▽馬     ▽帥
 6   .       .       .       .       .       .       .
 5   .       .       .       .       .       .       .
 4   .       .       .       .       .       .       .
 3   .       .       .       .       .       .       .
 2   .       .       .       .       .       .       .
 1  ▲帥      .       .       .       .       .       .
손패: ▲- ▽-
차례: ▲   ply: 300
""",
                    outcome=Outcome.DRAW,
                ),
            ),
        ),
    ),
)

SECTIONS = (
    INITIAL,
    LIEUTENANT_GENERAL_MOVES,
    SAMURAI_MOVES,
    NINJA_MOVES,
    MAJOR_GENERAL_MOVES,
    RIDER_MOVES,
    DROP_ROWS,
    DROP_SQUARES,
    DROP_STACK,
    DROP_ATTACK,
    HAND,
    NO_LEGAL_MOVE,
    REPETITION,
    MOVE_LIMIT,
)
