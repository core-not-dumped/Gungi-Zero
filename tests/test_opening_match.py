"""시작 판 대국을 묶어 두기. 판마다 따로 평가하는 신경망이면 한 판씩 둔 것과 같다."""

import pytest

from ai.gumbel import GumbelSearch
from ai.mcts import MCTS, MCTSAI
from ai.random_play import RandomAI
from eval.ladder import play_pair
from eval.opening_match import play_openings_together
from games.mini_gungi import MINI_GUNGI, Gungi
from games.tictactoe import TicTacToe
from scripts.shared.hyperparameters import EVALUATION_GUMBEL
from tests.stub_networks import PerBoardModule


def openings_of(game, count: int):
    start = game.initial_position()
    return [game.apply_move(start, move) for move in game.legal_moves(start)[:count]]


def search_of(method: str, game, network):
    if method == "puct":
        return MCTS(game, network, simulations=4)
    return GumbelSearch(game, network, simulations=4, config=EVALUATION_GUMBEL)


@pytest.mark.parametrize("method", ["puct", "gumbel"])
@pytest.mark.parametrize("game", [TicTacToe(), Gungi(MINI_GUNGI)], ids=["tictactoe", "mini"])
def test_playing_together_gives_the_pair_played_one_by_one(game, method: str) -> None:
    network = PerBoardModule(game.action_space_size).eval()
    openings = openings_of(game, 3)
    random_ai = ("random", lambda index: RandomAI(game, index))

    together = play_openings_together(
        game,
        openings,
        ("net", search_of(method, game, network)),
        random_ai,
        network=network,
        parallel=4,
    )
    search = search_of(method, game, network)
    alone = play_pair(
        game,
        ("net", lambda index: MCTSAI(search, temperature=0.0, seed=index)),
        random_ai,
        openings,
    )

    assert together == alone
    assert together.wins + together.draws + together.losses == 6
