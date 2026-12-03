"""규칙별 fixture 를 룰 엔진에 대어 본다. 판과 기대 정답은 `tests.gungi_fixtures` 가 갖는다."""

import pytest

from games.base import Outcome
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import MINI_GUNGI, SINGLE_TIER, EndReason, Gungi, GungiPosition
from tests import middle_fixtures
from tests.gungi_fixtures import SECTIONS, Fixture

FIXTURES = [fixture for section in SECTIONS for fixture in section.fixtures]
MIDDLE_FIXTURES = [fixture for section in middle_fixtures.SECTIONS for fixture in section.fixtures]


def check(game: Gungi, position: GungiPosition, legal: str | None, outcome: Outcome | None) -> None:
    assert game.outcome(position) is outcome
    moves = [game.render_move(move) for move in game.legal_moves(position)]
    if outcome is not None:
        assert moves == []
    if legal is not None:
        expected = legal.split()
        assert len(expected) == len(set(expected)), "기대 합법수에 같은 수가 두 번 적혔다"
        assert set(moves) == set(expected)


@pytest.mark.parametrize("fixture", FIXTURES, ids=[fixture.name for fixture in FIXTURES])
def test_the_engine_agrees_with_the_fixture(fixture: Fixture) -> None:
    check_fixture(Gungi(MINI_GUNGI), fixture)


@pytest.mark.parametrize("fixture", MIDDLE_FIXTURES, ids=lambda fixture: fixture.name)
def test_the_engine_agrees_with_the_middle_fixture(fixture: Fixture) -> None:
    check_fixture(Gungi(MIDDLE_GUNGI), fixture)


def check_fixture(game: Gungi, fixture: Fixture) -> None:
    start = game.parse(fixture.board)
    # 검토 문서에 실리는 그림이 텍스트 렌더 형식 그대로여야 한다.
    assert game.render(start) == fixture.board
    check(game, start, fixture.legal, fixture.outcome)

    for then in fixture.then:
        position = start
        for move in then.moves.split():
            position = game.apply_move(position, game.parse_move(move))
        assert game.render(position) == then.board
        check(game, position, then.legal, then.outcome)


@pytest.mark.parametrize(
    "fixture",
    [f for f in FIXTURES if "/" not in f.board and f.outcome is None],
    ids=lambda fixture: fixture.name,
)
def test_the_single_tier_variant_only_drops_the_stacking_moves(fixture: Fixture) -> None:
    game = Gungi(SINGLE_TIER)
    moves = " ".join(move for move in fixture.legal.split() if not move.endswith("^"))
    check(game, game.parse(fixture.board), moves, None)


def test_every_rule_has_a_fixture_and_the_names_are_unique() -> None:
    assert all(section.fixtures for section in (*SECTIONS, *middle_fixtures.SECTIONS))
    for fixtures in (FIXTURES, MIDDLE_FIXTURES):
        names = [fixture.name for fixture in fixtures]
        assert len(names) == len(set(names))


@pytest.mark.parametrize("name", ["first-has-no-move", "no-move-at-move-limit"])
def test_having_no_move_is_its_own_end_reason(name: str) -> None:
    game = Gungi(MINI_GUNGI)
    (fixture,) = (f for f in FIXTURES if f.name == name)
    assert game.end_reason(game.parse(fixture.board)) is EndReason.NO_LEGAL_MOVES


@pytest.mark.parametrize(
    "name", ["first-has-no-move", "second-has-no-move", "no-move-at-move-limit"]
)
def test_having_no_move_is_decided_by_the_board(name: str) -> None:
    game = Gungi(MINI_GUNGI)
    (fixture,) = (f for f in FIXTURES if f.name == name)
    assert fixture.outcome not in (None, Outcome.DRAW)
    assert game.board_outcome(game.parse(fixture.board)) is fixture.outcome
