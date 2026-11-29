"""미니 군의 튜닝의 상대 패널 채점 (ADR-0010)."""

from pathlib import Path

import pytest
import torch

from ai.resnet import ResNet
from scripts.shared.panel import (
    CHEAP_OPPONENTS,
    PANEL_OPPONENTS,
    Panel,
    file_sha256,
    panel_scorer,
)
from scripts.shared.setups import SETUPS

MINI = SETUPS["mini-gungi"]


def saved(path: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    network = ResNet(MINI.game.tensor_shape, MINI.game.action_space_size, MINI.network)
    torch.save(network.state_dict(), path)
    return path


def panel_of(path: Path) -> Panel:
    return Panel(path, "puct", file_sha256(path))


def test_the_score_is_the_sum_of_points_against_each_opponent(tmp_path: Path) -> None:
    fifth = saved(tmp_path / "fifth.pt", 1)
    graded = saved(tmp_path / "graded.pt", 2)

    _, score = panel_scorer(MINI, panel_of(fifth), simulations=2, device="cpu", openings=1)
    result = score(graded, "gumbel", PANEL_OPPONENTS)

    assert set(result) == {*PANEL_OPPONENTS, "total"}
    # 시작 판 하나에서 상대마다 두 판.
    assert all(0 <= result[name] <= 2 for name in PANEL_OPPONENTS)
    assert result["total"] == sum(result[name] for name in PANEL_OPPONENTS)
    assert set(score(graded, "gumbel", CHEAP_OPPONENTS)) == {*CHEAP_OPPONENTS, "total"}


def test_the_fingerprint_follows_the_fifth_opponent(tmp_path: Path) -> None:
    first = saved(tmp_path / "first.pt", 1)
    second = saved(tmp_path / "second.pt", 2)

    one, _ = panel_scorer(MINI, panel_of(first), simulations=2, device="cpu", openings=1)
    again, _ = panel_scorer(MINI, panel_of(first), simulations=2, device="cpu", openings=1)
    other, _ = panel_scorer(MINI, panel_of(second), simulations=2, device="cpu", openings=1)

    assert one == again != other


def test_a_changed_fifth_opponent_is_refused(tmp_path: Path) -> None:
    path = saved(tmp_path / "fifth.pt", 1)
    panel = panel_of(path)
    saved(path, 2)

    with pytest.raises(ValueError, match="체크포인트"):
        panel_scorer(MINI, panel, simulations=2, device="cpu", openings=1)
