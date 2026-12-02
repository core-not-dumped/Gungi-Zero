"""Elo 난이도 단계: 고르기, 저장하기, 상대 만들기."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ai.resnet import ResNet
from eval.elo import PairScore
from eval.solver import Value, Verdict
from scripts.play import level_options
from scripts.shared import levels as levels_module
from scripts.shared.levels import (
    Level,
    LevelSet,
    advisor,
    capped_targets,
    family_for,
    level_name,
    load_levels,
    next_probability,
    opponent_factory,
    pick_candidate,
    rating_against,
    save_levels,
    stepped_targets,
    with_copied_weights,
)
from scripts.shared.players import search_player
from scripts.shared.setups import SETUPS

SETUP = SETUPS["nano-gungi"]


def level(rating: float, simulations: int = 800, checkpoint: str = "a.pt") -> Level:
    return Level(rating, "network", checkpoint, simulations)


def test_stepped_targets_stop_once_the_top_is_close_enough() -> None:
    # 1400 과 맨 위 사이가 214 라 300 이하다.
    assert stepped_targets(600, 200, top=1614) == [600, 800, 1000, 1200, 1400]


def test_stepped_targets_add_one_more_while_the_gap_to_the_top_is_over_one_and_a_half_steps() -> (
    None
):
    # 1000 과 맨 위 사이가 350 이라 1200 을 더한다. 300 이면 더하지 않는다.
    assert stepped_targets(600, 200, top=1350) == [600, 800, 1000, 1200]
    assert stepped_targets(600, 200, top=1300) == [600, 800, 1000]


def test_a_top_below_the_first_target_keeps_only_the_first() -> None:
    assert stepped_targets(600, 200, top=500) == [600]


def test_an_even_score_against_a_fixed_opponent_takes_its_rating() -> None:
    scores = [PairScore("new", "old", 40, 20, 40)]
    assert rating_against(scores, {"old": 1169.0}, prior_draws=1.0) == pytest.approx(1169.0)


def test_the_rating_against_fixed_opponents_leaves_them_unchanged() -> None:
    # 616 점에는 75%, 1169 점에는 25%: 그 사이의 가운데쯤이다. 상대의 점수는 움직이지 않는다.
    scores = [PairScore("new", "a", 75, 0, 25), PairScore("new", "b", 25, 0, 75)]
    fixed = {"a": 616.0, "b": 1169.0}
    rating = rating_against(scores, fixed, prior_draws=0.0)

    assert rating == pytest.approx((616 + 1169) / 2)
    assert fixed == {"a": 616.0, "b": 1169.0}


def test_a_clean_sweep_is_kept_finite_by_the_prior_draws() -> None:
    rating = rating_against([PairScore("new", "a", 100, 0, 0)], {"a": 0.0}, prior_draws=1.0)
    assert 800 < rating < 1000


def test_targets_are_kept_below_the_top_level() -> None:
    assert capped_targets([600, 700, 800, 900], 905, margin=20) == [600, 700, 800, 885]


def test_targets_capped_to_the_same_rating_are_kept_once() -> None:
    assert capped_targets([600, 900, 1000], 850, margin=20) == [600, 830]


def test_the_probability_is_interpolated_between_the_ratings_around_the_target() -> None:
    measured = {0.1: 880.0, 0.3: 700.0, 0.5: 500.0}

    assert next_probability(measured, 600) == pytest.approx(0.4)
    assert next_probability(measured, 790) == pytest.approx(0.2)


def test_a_target_outside_the_measured_ratings_moves_toward_the_ends() -> None:
    measured = {0.1: 880.0, 0.5: 500.0}

    # 가장 약하게 섞은 것보다 세게: 확률을 줄인다.
    assert next_probability(measured, 900) == pytest.approx(0.05)
    # 가장 세게 섞은 것보다 약하게: 확률을 늘린다.
    assert next_probability(measured, 400) == pytest.approx(0.75)


def test_ratings_out_of_order_still_give_a_probability_between_the_nearest() -> None:
    measured = {0.1: 700.0, 0.2: 760.0, 0.3: 600.0}

    assert 0.1 <= next_probability(measured, 730) <= 0.3


# 묶음마다 `{확률: 점수}`. 앞의 것이 그럴듯하다.
NARROW = {0.5: 860.0, 1.0: 815.0}
WIDE = {0.5: 720.0, 1.0: 590.0}


def test_a_target_goes_to_the_first_family_whose_ratings_reach_it() -> None:
    assert family_for([NARROW, WIDE], 830, tolerance=20) == 0
    # 815 에서 20 을 더 내려가도 800 이 끝이다.
    assert family_for([NARROW, WIDE], 795, tolerance=20) == 0
    assert family_for([NARROW, WIDE], 700, tolerance=20) == 1


def test_a_target_no_family_reaches_goes_to_the_nearest_one() -> None:
    assert family_for([NARROW, WIDE], 400, tolerance=20) == 1
    assert family_for([NARROW, WIDE], 950, tolerance=20) == 0


def test_the_first_family_with_a_close_candidate_is_preferred() -> None:
    narrow = {1.0: 812.0}
    wide = {0.3: 800.0}

    # 넓은 것이 더 가깝지만 좁은 것도 오차 안이다.
    assert pick_candidate([narrow, wide], 800, tolerance=20) == (0, 1.0)
    assert pick_candidate([narrow, wide], 800, tolerance=10) == (1, 0.3)


def test_without_a_close_candidate_the_nearest_of_all_is_picked() -> None:
    assert pick_candidate([NARROW, WIDE], 650, tolerance=20) == (1, 1.0)


def test_the_weights_are_copied_and_the_solution_is_left_in_place(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "generation-0005.pt").write_bytes(b"weights")
    weak = Level(600, "network", str(run / "generation-0005.pt"), 32, 0.5, 4, 0.03)
    top = Level(900, "perfect", "solutions/nano-gungi.pickle")

    copied = with_copied_weights(LevelSet("nano-gungi", (weak, top)), tmp_path / "levels" / "nano")

    moved = tmp_path / "levels" / "nano" / "generation-0005.pt"
    assert copied.levels == (replace(weak, path=str(moved)), top)
    assert moved.read_bytes() == b"weights"
    # 원래 학습 폴더를 지워도 남는다.
    (run / "generation-0005.pt").unlink()
    assert moved.is_file()


def test_levels_survive_saving_and_loading(tmp_path: Path) -> None:
    mixed = Level(201.5, "network", "a.pt", 4, 0.35)
    levels = LevelSet("nano-gungi", (mixed, Level(409, "perfect", "s.pickle")))
    path = tmp_path / "sub" / "levels.json"

    save_levels(levels, path)

    assert load_levels(path) == levels


def test_a_file_in_another_format_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "levels.json"
    path.write_text(
        '{"game": "nano-gungi", "simulations": 2, "levels": '
        '[{"rating": 1, "checkpoint": "a.pt", "random_probability": 0}]}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_levels(path)


def test_a_search_level_survives_saving_and_loading_and_is_named_with_its_depth(
    tmp_path: Path,
) -> None:
    levels = LevelSet("mini-gungi", (Level(749.6, "search", depth=2), level(900)))
    path = tmp_path / "levels.json"
    save_levels(levels, path)

    loaded = load_levels(path)

    assert loaded == levels
    assert level_name(loaded.levels[0]) == "탐색 AI 깊이 2 (Elo 750)"
    assert level_name(loaded.levels[1]) == "Elo 900"


def test_the_search_opponent_plays_the_alphabeta_move() -> None:
    mini = SETUPS["mini-gungi"]
    game = mini.game
    start = game.initial_position()
    choose = opponent_factory(mini, Level(600, "search", depth=1))(game, 0)

    assert choose(start) == search_player(mini, 1, seed=0).choose(start)


def test_the_perfect_level_is_named_as_such() -> None:
    assert level_name(level(512.4)) == "Elo 512"
    assert level_name(Level(1490.6, "perfect", "s.pickle")) == "Elo 1491 (완벽)"


def test_an_opponent_plays_legal_moves_from_a_saved_checkpoint(tmp_path: Path) -> None:
    game = SETUP.game
    torch.manual_seed(0)
    network = ResNet(game.tensor_shape, game.action_space_size, SETUP.network)
    path = tmp_path / "generation-0001.pt"
    torch.save(network.state_dict(), path)

    make = opponent_factory(SETUP, Level(100, "network", str(path), 2, 0.5, 2, 0.1))
    choose = make(game, 3)
    position = game.initial_position()
    while game.outcome(position) is None:
        move = choose(position)
        assert move in game.legal_moves(position)
        position = game.apply_move(position, move)


def test_a_missing_checkpoint_is_reported_when_the_factory_is_built(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        opponent_factory(SETUP, level(100, 2, str(tmp_path / "none.pt")))


def test_the_perfect_opponent_plays_the_moves_of_the_solution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    game = SETUP.game
    start = game.initial_position()
    good = game.legal_moves(start)[0]

    class OneGoodMove:
        """`good` 를 둔 국면만 상대가 지는 풀이."""

        def __init__(self) -> None:
            self.game = game

        def value(self, position: object) -> Value:
            if position == game.apply_move(start, good):
                return Value(Verdict.LOSS, 3)
            return Value(Verdict.DRAW, None)

    monkeypatch.setattr(levels_module, "load_solution_once", lambda setup, path: OneGoodMove())

    choose = opponent_factory(SETUP, Level(1500, "perfect", "s.pickle"))(game, 0)

    assert choose(start) == good


def test_the_play_screen_offers_random_first_then_the_saved_levels(tmp_path: Path) -> None:
    game = SETUP.game
    network = ResNet(game.tensor_shape, game.action_space_size, SETUP.network)
    checkpoint = tmp_path / "generation-0001.pt"
    torch.save(network.state_dict(), checkpoint)
    path = tmp_path / "nano-gungi.json"
    save_levels(LevelSet("nano-gungi", (level(201.4, 2, str(checkpoint)),)), path)

    offered = level_options(tmp_path)

    # 단계 파일이 있는 게임의 판에만 난이도가 있다.
    assert list(offered) == ["나노 3x4"]
    options = offered["나노 3x4"]

    assert [name for name, _ in options] == ["Elo 0", "Elo 201"]


def test_the_mini_play_screen_lists_the_search_ai_among_the_levels_by_rating(
    tmp_path: Path,
) -> None:
    mini = SETUPS["mini-gungi"]
    network = ResNet(mini.game.tensor_shape, mini.game.action_space_size, mini.network)
    checkpoint = tmp_path / "generation-0001.pt"
    torch.save(network.state_dict(), checkpoint)
    networks = [Level(rating, "network", str(checkpoint), 2) for rating in (598.0, 1203.0)]
    searches = [Level(rating, "search", depth=depth) for depth, rating in ((1, 616.0), (2, 1169.0))]
    path = tmp_path / "mini-gungi.json"
    save_levels(LevelSet("mini-gungi", (networks[0], searches[0], searches[1], networks[1])), path)

    options = level_options(tmp_path)["미니 5x5"]

    assert [name for name, _ in options] == [
        "Elo 0",
        "Elo 598",
        "탐색 AI 깊이 1 (Elo 616)",
        "탐색 AI 깊이 2 (Elo 1169)",
        "Elo 1203",
    ]


def test_without_a_level_file_the_play_screen_has_no_levels(tmp_path: Path) -> None:
    assert level_options(tmp_path / "none") == {}


def test_the_advisor_ranks_the_moves_of_the_strongest_network(tmp_path: Path) -> None:
    game = SETUP.game
    torch.manual_seed(0)
    network = ResNet(game.tensor_shape, game.action_space_size, SETUP.network)
    path = tmp_path / "generation-0001.pt"
    torch.save(network.state_dict(), path)
    weak = Level(100, "network", str(tmp_path / "none.pt"), 2, 0.5, 2, 0.1)
    strong = Level(300, "network", str(path), 2, 0.0)
    levels = LevelSet("nano-gungi", (weak, strong, Level(400, "perfect", "s.pickle")))

    advise = advisor(SETUP, levels, simulations=8)
    assert advise is not None
    ranked, value = advise(game.initial_position())

    # 형세: 둘 차례인 쪽 시점의 루트 Q.
    assert -1.0 <= value <= 1.0

    shares = [share for _, share in ranked]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) == pytest.approx(1.0)
    assert {move for move, _ in ranked} == set(game.legal_moves(game.initial_position()))


def test_without_a_network_level_there_is_no_advisor() -> None:
    levels = LevelSet("nano-gungi", (Level(400, "perfect", "s.pickle"),))

    assert advisor(SETUP, levels, simulations=8) is None
