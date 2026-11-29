"""연습용 판 캐시가 낡은 파일을 돌려주지 않는지."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import pytest

from scripts.shared import dev_trials as module
from scripts.shared.dev_trials import DEV_TRIAL_SEED, cached_dev_trials, engine_version

FRESH = ("fresh",)


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    calls: list[Any] = []

    def fake_dev_trials(solution: Any) -> tuple[str, ...]:
        calls.append(solution)
        return FRESH

    monkeypatch.setattr(module, "dev_trials", fake_dev_trials)
    solution = tmp_path / "solution.pickle"
    solution.write_bytes(b"")
    return solution, tmp_path / "dev.pickle"


def write_cache(cache: Path, saved: object, solution: Path) -> None:
    cache.write_bytes(pickle.dumps(saved))
    # 풀이보다 새 파일로 둔다. 풀이 시각으로는 낡지 않았다.
    later = solution.stat().st_mtime + 10
    os.utime(cache, (later, later))


def current_key() -> dict[str, object]:
    return {"engine": engine_version(), "seed": DEV_TRIAL_SEED}


def test_matching_cache_is_read(paths: tuple[Path, Path]) -> None:
    solution, cache = paths
    write_cache(cache, {"key": current_key(), "trials": ("cached",)}, solution)
    assert cached_dev_trials(None, solution, cache) == ("cached",)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "saved",
    [
        # 엔진 버전이 없던 예전 모양.
        ("old",),
        {"key": {"engine": "older engine", "seed": DEV_TRIAL_SEED}, "trials": ("old",)},
        {"key": {"engine": engine_version(), "seed": DEV_TRIAL_SEED + 1}, "trials": ("old",)},
    ],
)
def test_stale_cache_is_redrawn(paths: tuple[Path, Path], saved: object) -> None:
    solution, cache = paths
    write_cache(cache, saved, solution)
    assert cached_dev_trials(None, solution, cache) == FRESH  # type: ignore[arg-type]
    # 다시 뽑은 것을 지금 키로 남겨 다음에는 읽는다.
    assert pickle.loads(cache.read_bytes()) == {"key": current_key(), "trials": FRESH}


def test_cache_older_than_solution_is_redrawn(paths: tuple[Path, Path]) -> None:
    solution, cache = paths
    write_cache(cache, {"key": current_key(), "trials": ("old",)}, solution)
    newer = cache.stat().st_mtime + 10
    os.utime(solution, (newer, newer))
    assert cached_dev_trials(None, solution, cache) == FRESH  # type: ignore[arg-type]


def test_engine_version_changes_with_engine_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = engine_version()
    assert before == engine_version()
    copy = tmp_path / "engine"
    copy.mkdir()
    for file in Path(module.engine.__file__).parent.glob("*.py"):
        (copy / file.name).write_bytes(file.read_bytes())
    (copy / "rules.py").write_bytes((copy / "rules.py").read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(module.engine, "__file__", str(copy / "__init__.py"))
    assert engine_version() != before
