"""튜닝에 쓰는 연습용 시험 판. 2.5단계의 시험 판 200개와 겹치지 않는다.

시험 판 점수를 보며 설정을 고르면 그 200판에 맞춰진다. 층과 개수는 같고 시드만 다르게 뽑아,
시험 판과 신경망에 같은 판(정규형의 `board_key`)은 뺀다.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

import engine
import games.mini_gungi
import games.nano_gungi
from eval.solver import Solution
from eval.trial_positions import Trial, select_trials
from scripts.shared.trials import nano_trials, strata_of

DEV_CACHE = Path("solutions/nano-gungi-dev-trials.pickle")


DEV_TRIAL_SEED = 1
# 연습용 판의 지문(`scripts.shared.trials.fingerprint`). 4단계의 비교(ADR-0009)는 이 판에서 잰다.
DEV_TRIAL_FINGERPRINT = "d4720e6c17e77d1edd078b2f7ff2b5089b0941c9a287fac37016a0811f2a5d08"


def dev_trials(solution: Solution[Any, Any]) -> tuple[Trial[Any], ...]:
    return select_trials(
        solution,
        strata_of(solution),
        seed=DEV_TRIAL_SEED,
        exclude=[trial.position for trial in nano_trials(solution)],
    )


def engine_version() -> str:
    """룰 엔진과 군의 어댑터 소스를 요약한 값.

    캐시에 담긴 국면은 이 코드의 객체다. 코드가 바뀌면 예전 pickle 이 지금 클래스에 없는 모양으로
    살아나 채점 중에야 깨질 수 있다 (2026-11-29, 3단계의 `board_key_hash`). 주석만 바꿔도 값이
    달라지지만 그때는 다시 뽑을 뿐이다.
    """
    files = sorted(Path(engine.__file__).parent.glob("*.py"))
    files += [Path(games.mini_gungi.__file__), Path(games.nano_gungi.__file__)]
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def cached_dev_trials(
    solution: Solution[Any, Any], solution_path: Path, cache: Path
) -> tuple[Trial[Any], ...]:
    """뽑으려면 도달 가능한 상태를 두 번 돌아야 해서 파일에 남긴다. 풀이 파일이 더 새롭거나,
    엔진 버전(`engine_version`)이나 시드가 다르면 다시 뽑는다. 파일은 이 함수가 쓴 것만 읽는다.
    """
    key = {"engine": engine_version(), "seed": DEV_TRIAL_SEED}
    if cache.is_file() and cache.stat().st_mtime >= solution_path.stat().st_mtime:
        with cache.open("rb") as file:
            saved = pickle.load(file)
        # 엔진 버전이 없던 예전 파일은 시험 판 tuple 만 담았다.
        if isinstance(saved, dict) and saved.get("key") == key:
            return saved["trials"]
    trials = dev_trials(solution)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as file:
        pickle.dump({"key": key, "trials": trials}, file)
    return trials
