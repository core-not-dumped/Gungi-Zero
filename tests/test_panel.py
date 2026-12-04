"""미니 군의 튜닝의 상대 패널 채점 (ADR-0010)."""

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest
import torch

from ai.resnet import ResNet
from scripts.shared.panel import (
    CHEAP_OPPONENTS,
    PANEL_OPPONENTS,
    Panel,
    _score_in_a_process,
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


def test_scoring_the_opponents_in_other_processes_gives_each_opponents_own_points(
    tmp_path: Path,
) -> None:
    """상대마다 프로세스를 나눠 채점하면 상대마다의 승점은 상대 하나를 새 프로세스에서 채점한 값과
    같고, 합은 그 합이며, 지문은 그대로다. (무작위 신경망으로는 같은 프로세스 안에서 앞선 상대를
    채점한 뒤의 값과 같다고 못 한다 — 동점에 가까운 평가에서 수가 갈린다. 학습한 신경망·GPU 에서
    순차 채점과 같은 것은 `docs/adr/0013` 의 측정이다.)"""
    fifth = saved(tmp_path / "fifth.pt", 1)
    graded = saved(tmp_path / "graded.pt", 2)
    panel = panel_of(fifth)
    kwargs = {"simulations": 2, "device": "cpu", "openings": 2}

    serial_fingerprint, _ = panel_scorer(MINI, panel, **kwargs)
    fingerprint, parallel = panel_scorer(MINI, panel, workers=3, **kwargs)
    result = parallel(graded, "gumbel", PANEL_OPPONENTS)

    def in_a_new_process(name: str) -> float:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            return pool.submit(
                _score_in_a_process,
                "mini-gungi",
                panel,
                2,
                "cpu",
                2,
                graded,
                "gumbel",
                name,
                "python",
            ).result()

    expected = {name: in_a_new_process(name) for name in PANEL_OPPONENTS}
    assert fingerprint == serial_fingerprint
    assert result == {**expected, "total": sum(expected.values())}
    # 일부 상대만, 한 상대만 물어도 된다.
    assert set(parallel(graded, "gumbel", CHEAP_OPPONENTS)) == {*CHEAP_OPPONENTS, "total"}
    assert parallel(graded, "gumbel", ("random",)) == {
        "random": result["random"],
        "total": result["random"],
    }


def test_the_search_engine_reaches_every_search_opponent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """탐색 AI 를 Rust 로 둘지는 패널의 지문이 아니라 속도의 선택이다 (같은 수를 둔다)."""
    import scripts.shared.panel as panel_module

    asked: list[tuple[int, str]] = []
    real = panel_module.search_player

    def spy(setup, depth, seed, *, engine="python"):
        asked.append((depth, engine))
        return real(setup, depth, seed)

    monkeypatch.setattr(panel_module, "search_player", spy)
    fifth = saved(tmp_path / "fifth.pt", 1)
    graded = saved(tmp_path / "graded.pt", 2)
    kwargs = {"simulations": 2, "device": "cpu", "openings": 1}

    default_fingerprint, _ = panel_scorer(MINI, panel_of(fifth), **kwargs)
    fingerprint, score = panel_scorer(MINI, panel_of(fifth), search_engine="rust", **kwargs)
    score(graded, "gumbel", ("search-1", "search-3"))

    assert fingerprint == default_fingerprint
    assert {engine for _, engine in asked} == {"rust"}
    assert {depth for depth, _ in asked} == {1, 3}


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
