"""가끔 아무 수나 두는 AI."""

from collections import Counter

import pytest

from eval.careless import CarelessAI
from games.tictactoe import TicTacToe

GAME = TicTacToe()
START = GAME.initial_position()
BEST = GAME.legal_moves(START)[4]


class Always:
    def choose(self, position):
        return BEST


def choices(probability: float, seed: int = 0, count: int = 300) -> Counter:
    ai = CarelessAI(GAME, Always(), probability, seed=seed)
    return Counter(ai.choose(START) for _ in range(count))


def test_without_carelessness_it_plays_the_moves_of_the_ai() -> None:
    assert choices(0.0) == {BEST: 300}


def test_always_careless_plays_every_legal_move() -> None:
    assert set(choices(1.0)) == set(GAME.legal_moves(START))


def test_half_careless_mixes_both() -> None:
    found = choices(0.5)

    # 절반은 AI 의 수이고, 나머지의 1/9 도 우연히 같은 수다: 300 x 5/9 = 167.
    assert 140 < found[BEST] < 195
    assert len(found) == len(GAME.legal_moves(START))


def test_a_careless_move_is_uniform_even_as_the_first_move() -> None:
    """ "아무 수나 둘까" 와 "어느 수를 둘까" 가 얽히면 시드마다의 첫 수가 한쪽에 치우친다."""
    first: Counter = Counter()
    for seed in range(4000):
        first += choices(0.5, seed=seed, count=1)

    del first[BEST]
    # 나머지 여덟 수가 4000 / 2 / 9 = 222번 안팎이다.
    assert len(first) == 8
    assert all(170 < count < 275 for count in first.values())


def test_the_same_seed_plays_the_same_moves() -> None:
    assert choices(0.5, seed=3) == choices(0.5, seed=3)
    assert choices(0.5, seed=3) != choices(0.5, seed=4)


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_a_probability_outside_the_range_is_refused(probability: float) -> None:
    with pytest.raises(ValueError, match="확률"):
        CarelessAI(GAME, Always(), probability)
