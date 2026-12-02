"""M9: 많이 틀린 국면의 보관함과, 거기서 시작하는 자가 대국."""

import random
from collections import Counter
from typing import Any

import pytest

from ai.episode import Episode
from ai.regret import RegretBuffer, RegretStarts
from ai.self_play import SelfPlayResult
from games.base import Outcome
from games.tictactoe import TicTacToe

GAME = TicTacToe()


def buffer(size: int = 3, temperature: float = 0.1, update: float = 0.5) -> RegretBuffer[Any]:
    return RegretBuffer(size=size, temperature=temperature, update=update)


def held(of: RegretBuffer[Any]) -> dict[Any, float]:
    return {entry.position: entry.regret for entry in of.entries}


# --- 보관함 --------------------------------------------------------------------------------------


def test_a_position_is_added_while_there_is_room() -> None:
    kept = buffer(size=2)
    kept.add("a", 0.0)
    kept.add("b", 0.3)

    assert held(kept) == {"a": 0.0, "b": 0.3}


def test_a_full_buffer_replaces_its_least_wrong_position_only_by_a_more_wrong_one() -> None:
    kept = buffer(size=2)
    kept.add("a", 0.5)
    kept.add("b", 0.3)
    kept.add("equal", 0.3)
    kept.add("less", 0.1)
    assert held(kept) == {"a": 0.5, "b": 0.3}

    kept.add("more", 0.4)
    assert held(kept) == {"a": 0.5, "more": 0.4}


def test_a_position_is_kept_once_with_its_old_value() -> None:
    kept = buffer()
    kept.add("a", 0.5)
    kept.add("a", 0.9)

    assert [(entry.position, entry.regret) for entry in kept.entries] == [("a", 0.5)]


def test_the_value_moves_toward_the_new_one() -> None:
    kept = buffer(update=0.25)
    kept.add("a", 0.8)
    kept.revise(kept.entries[0], 0.4)

    # 0.75 x 0.8 + 0.25 x 0.4
    assert held(kept) == pytest.approx({"a": 0.7})


def drawn(kept: RegretBuffer[Any], count: int = 4000) -> dict[Any, float]:
    rng = random.Random(0)
    counts = Counter(kept.draw(rng).position for _ in range(count))
    return {position: counts[position] / count for position in held(kept)}


def test_a_position_is_drawn_by_the_power_of_its_regret() -> None:
    kept = buffer(temperature=0.5)
    for position, regret in (("a", 0.1), ("b", 0.2), ("c", 0.3)):
        kept.add(position, regret)

    # 제곱의 비는 1 : 4 : 9 다.
    assert drawn(kept) == pytest.approx({"a": 1 / 14, "b": 4 / 14, "c": 9 / 14}, abs=0.03)


def test_tiny_regrets_do_not_underflow_at_a_low_temperature() -> None:
    kept = buffer(temperature=0.1)
    # 그대로 10제곱하면 둘 다 0 이 된다.
    kept.add("a", 1e-40)
    kept.add("b", 1e-40)

    assert drawn(kept) == pytest.approx({"a": 0.5, "b": 0.5}, abs=0.03)


def test_positions_without_regret_are_drawn_evenly() -> None:
    kept = buffer()
    kept.add("a", 0.0)
    kept.add("b", 0.0)

    assert drawn(kept) == pytest.approx({"a": 0.5, "b": 0.5}, abs=0.03)


def test_an_empty_buffer_cannot_be_drawn_from() -> None:
    with pytest.raises(ValueError):
        buffer().draw(random.Random(0))


# --- 시작 국면 -----------------------------------------------------------------------------------


def played(regrets: tuple[float, ...], *, start: Any = None) -> SelfPlayResult[Any, Any]:
    """앞에서부터 둔 대국. 결과는 보지 않는다."""
    position = GAME.initial_position() if start is None else start
    moves = []
    for _ in regrets:
        moves.append(GAME.legal_moves(position)[0])
        position = GAME.apply_move(position, moves[-1])
    return SelfPlayResult(Episode(tuple(moves), position, Outcome.DRAW), (), 0, regrets)


def after(count: int) -> Any:
    position = GAME.initial_position()
    for _ in range(count):
        position = GAME.apply_move(position, GAME.legal_moves(position)[0])
    return position


def starts(kept: RegretBuffer[Any], fraction: float = 1.0, **options: Any) -> RegretStarts:
    options.setdefault("otherwise", None)
    return RegretStarts(GAME, kept, fraction=fraction, **options)


def test_the_most_wrong_position_of_each_game_is_added() -> None:
    kept = buffer()
    chooser = starts(kept)
    for _ in range(2):
        assert chooser.choose(random.Random(0)) is None

    # 둘째 대국은 2수와 3수 뒤가 같은 값이라 앞의 것이다.
    chooser.learn([played((0.1, 0.4, 0.2)), played((0.1, 0.2, 0.3, 0.3))])

    assert held(kept) == {after(1): 0.4, after(2): 0.3}


def test_the_candidate_is_found_from_where_the_game_started() -> None:
    kept = buffer()
    chooser = starts(kept, otherwise=lambda rng: after(2))
    chooser.choose(random.Random(0))

    chooser.learn([played((0.1, 0.4), start=after(2))])

    assert held(kept) == {after(3): 0.4}


def test_an_excluded_position_is_not_added() -> None:
    kept = buffer()
    chooser = starts(kept, excluded={GAME.board_key(after(1))})
    for _ in range(2):
        chooser.choose(random.Random(0))

    metrics = chooser.learn([played((0.1, 0.4)), played((0.1, 0.2, 0.3))])

    assert held(kept) == {after(2): 0.3}
    assert metrics["regret_buffer/positions"] == 1


def test_a_game_from_the_buffer_revises_the_value_of_its_start() -> None:
    kept = buffer()
    kept.add(after(2), 0.8)
    chooser = starts(kept)
    for _ in range(2):
        assert chooser.choose(random.Random(0)) == after(2)

    # 시작한 국면의 값은 첫 수의 것이다. 같은 국면에서 둘이 시작하면 차례로 고친다.
    results = [played((0.4, 0.3), start=after(2)), played((0.2, 0.1), start=after(2))]
    metrics = chooser.learn(results)

    # (0.8 + 0.4) / 2 = 0.6, (0.6 + 0.2) / 2 = 0.4. 후보는 이미 있는 그 국면이라 넣지 않는다.
    assert held(kept) == pytest.approx({after(2): 0.4})
    assert metrics == pytest.approx(
        {
            "regret_buffer/starts": 2,
            "regret_buffer/positions": 1,
            "regret_buffer/regret_mean": 0.4,
        }
    )


def test_values_are_revised_before_a_candidate_takes_a_place() -> None:
    kept = buffer(size=1)
    kept.add(after(2), 0.8)
    chooser = starts(kept)
    chooser.choose(random.Random(0))

    # 값이 0.4 로 낮아진 뒤라 0.5 인 후보가 자리를 차지한다.
    chooser.learn([played((0.0, 0.5), start=after(2))])

    assert held(kept) == {after(3): 0.5}


def test_the_rest_of_the_games_follow_the_usual_rule() -> None:
    kept = buffer()
    kept.add(after(2), 0.8)
    chooser = starts(kept, fraction=0.25, otherwise=lambda rng: after(1))
    rng = random.Random(0)

    chosen = Counter(chooser.choose(rng) for _ in range(2000))

    assert chosen.keys() == {after(1), after(2)}
    assert chosen[after(2)] / 2000 == pytest.approx(0.25, abs=0.03)


def test_an_empty_buffer_starts_every_game_by_the_usual_rule() -> None:
    chooser = starts(buffer(), otherwise=lambda rng: after(1))
    rng = random.Random(0)
    before = rng.getstate()

    assert {chooser.choose(rng) for _ in range(20)} == {after(1)}
    assert rng.getstate() == before
