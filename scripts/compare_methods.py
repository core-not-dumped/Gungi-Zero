"""탐색 방식 비교 (4단계, ADR-0009): 나노 군의에서 PUCT 와 Gumbel 을 탐색 횟수마다 학습해 연습용
판으로 채점하고, 기록을 읽어 5단계에 쓸 방식을 실험 전에 적어 둔 규칙으로 고른다.

uv run python -m scripts.compare_methods --device cuda            # 30개 실행. 끝난 것은 건너뛴다
uv run python -m scripts.compare_methods --simulations 16 --seeds 0
uv run python -m scripts.compare_methods --decide                 # 규칙 실행

실행 하나는 (탐색 방식, 탐색 횟수, 시드)이다. 공통 하이퍼파라미터는 나노의 t056 그대로이고 방식과
탐색 횟수만 바꾼다. 100세대를 학습해 20세대마다 체크포인트를 남기고, 바로 연습용 판 200개에서
채점한다.

- 주 점수: 100세대를 PUCT 50 으로.
- 보조 점수: 저장한 세대(20·40·60·80·100)를 각자의 방식으로, 학습 때의 탐색 횟수에서. Gumbel 은
  노이즈를 끈다.

끝난 실행은 기록 파일(`--records`, JSON 한 줄씩)에 한 줄을 남긴다. 기록이 있는 실행은 다시 돌리지
않는다. 기록 없이 체크포인트만 남은 폴더(멈춘 실행)는 이름 뒤에 `-stopped-<시각>` 을 붙여 비켜 두고
처음부터 다시 학습한다. 연습용 판의 지문이 ADR-0009 의 값이 아니면 학습 전에 멈춘다.

`--decide` 는 기록만 읽는다. 30개가 모두 있지 않거나 다른 실험의 기록이 섞였으면 판단하지 않는다.
시험 판은 규칙을 실행한 뒤에 `scripts.grade` 로 채점한다 (ADR-0009).

작업자 수는 나노 기본값(8)이라 다른 학습과 함께 돌리지 않는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from ai.checkpoint import generation_files, has_checkpoints
from games.mini_gungi import Gungi
from scripts.shared.dev_trials import DEV_CACHE, DEV_TRIAL_FINGERPRINT, cached_dev_trials
from scripts.shared.grading import grade_trials
from scripts.shared.loggers import (
    WANDB_PROJECT,
    PrintingLogger,
    TeeLogger,
    TimingLogger,
    WandbLogger,
)
from scripts.shared.overrides import apply_overrides
from scripts.shared.setups import SEARCH_METHODS, SETUPS, GameSetup
from scripts.shared.solution import SOLUTION_PATH, load_solution_of
from scripts.shared.training import CHECKPOINT_ROOT
from scripts.shared.training import run as train_run
from scripts.shared.trials import fingerprint

GAME = "nano-gungi"

# 비교 실험 (ADR-0009 "비교 실험"). 바꾸면 ADR 을 고친다.
COMPARED_SIMULATIONS = (4, 8, 16, 32, 100)
SEEDS = (0, 1, 2)
GENERATIONS = 100
# 보조 점수의 학습 곡선: 세대 수를 이만큼으로 나눠 체크포인트를 남기고 모두 채점한다.
CURVE_POINTS = 5
# 주 점수의 심판 (ADR-0009 "왜 심판이 PUCT 50 인가").
PRIMARY_METHOD = "puct"
PRIMARY_SIMULATIONS = 50

# 선택 규칙 (ADR-0009 "선택 규칙"). 3시드 평균의 차이를 판 수로 본다.
THRESHOLD = 3
# 조항 1·2 가 비교하는 탐색 횟수.
DECIDING_SIMULATIONS = 16
# 조항 4 가 보는 탐색 횟수.
GUARD_SIMULATIONS = 100
# 조항 3 에서 고르는 방식. 이미 검증한 기본값이다.
DEFAULT_METHOD = "puct"

RECORDS = CHECKPOINT_ROOT / "compare-methods" / "records.jsonl"


def base_setup() -> GameSetup:
    """실행마다 방식과 탐색 횟수만 바꾸는 공통 설정 (t056)."""
    return SETUPS[GAME]


def run_setup(base: GameSetup, method: str, simulations: int, *, generations: int) -> GameSetup:
    """실행 하나의 설정. t056 에서 탐색 방식과 탐색 횟수, 체크포인트 간격만 바꾼다. Gumbel 은
    PUCT 고유 값(루트 노이즈, temperature 수) 대신 `GUMBEL` 을 쓴다 (`with_method`)."""
    every = max(1, generations // CURVE_POINTS)
    return apply_overrides(
        base, {"method": method, "simulations": simulations, "checkpoint_every": every}
    )


def run_name(method: str, simulations: int, seed: int) -> str:
    return f"{method}-sims{simulations}-seed{seed}"


def start_wandb(
    mode: Literal["online", "offline", "disabled"],
    *,
    name: str,
    group: str,
    config: dict[str, Any],
) -> Any:
    """wandb run 을 연다. torch 처럼 무거워 쓸 때 import 한다."""
    import wandb

    return wandb.init(
        project=WANDB_PROJECT,
        job_type="compare",
        name=name,
        group=group,
        config=config,
        mode=mode,
    )


# --- 규칙 -------------------------------------------------------------------


class MissingRecords(ValueError):
    """규칙이 판단할 기록이 모자라거나 이 실험의 것이 아니다."""


@dataclass(frozen=True)
class Decision:
    """규칙의 결론. `method` 가 없으면 조항 4 라 따로 정한다."""

    method: str | None
    clause: int
    # 비교한 점수 이름(`primary@16` 따위) → 방식 → 3시드 평균.
    scores: dict[str, dict[str, float]]


Key = tuple[str, int, int]


def _index(rows: Sequence[Mapping[str, Any]]) -> dict[Key, Mapping[str, Any]]:
    """기록을 (방식, 탐색 횟수, 시드)로 찾는다. 30개가 이 실험의 것으로 모두 있어야 한다."""
    index: dict[Key, Mapping[str, Any]] = {}
    problems = []
    for row in rows:
        key = (row["method"], row["simulations"], row["seed"])
        if key in index:
            problems.append(f"{key} 가 두 번 있다")
        index[key] = row
    wanted = [
        (method, simulations, seed)
        for method in SEARCH_METHODS
        for simulations in COMPARED_SIMULATIONS
        for seed in SEEDS
    ]
    missing = [key for key in wanted if key not in index]
    if missing:
        problems.append(f"실행이 빠졌다: {missing}")
    for key in wanted:
        row = index.get(key)
        if row is None:
            continue
        graded = [row["primary"], *row["secondary"]]
        if row["generations"] != GENERATIONS or row["primary"]["generation"] != GENERATIONS:
            problems.append(f"{key} 는 {GENERATIONS}세대 실행이 아니다")
        elif row["secondary"][-1]["generation"] != GENERATIONS:
            problems.append(f"{key} 의 보조 점수에 {GENERATIONS}세대가 없다")
        if any(result["fingerprint"] != DEV_TRIAL_FINGERPRINT for result in graded):
            problems.append(f"{key} 는 다른 연습용 판에서 채점했다")
    if problems:
        raise MissingRecords("; ".join(problems))
    return index


def decide(rows: Sequence[Mapping[str, Any]]) -> Decision:
    """ADR-0009 의 선택 규칙. 차이는 3시드의 합으로 비교해 평균의 반올림 오차를 피한다."""
    index = _index(rows)
    scores: dict[str, dict[str, float]] = {}

    def sums(
        name: str, simulations: int, score: Callable[[Mapping[str, Any]], int]
    ) -> dict[str, int]:
        totals = {
            method: sum(score(index[(method, simulations, seed)]) for seed in SEEDS)
            for method in SEARCH_METHODS
        }
        scores[f"{name}@{simulations}"] = {
            method: total / len(SEEDS) for method, total in totals.items()
        }
        return totals

    def primary(row: Mapping[str, Any]) -> int:
        return row["primary"]["passed"]

    def secondary(row: Mapping[str, Any]) -> int:
        return row["secondary"][-1]["passed"]

    margin = THRESHOLD * len(SEEDS)
    guard = sums("primary", GUARD_SIMULATIONS, primary)
    compared = [
        (1, sums("primary", DECIDING_SIMULATIONS, primary)),
        (2, sums("secondary", DECIDING_SIMULATIONS, secondary)),
    ]
    # 4. 1~3 과 상관없이 보고하고 따로 정한다.
    if guard["puct"] - guard["gumbel"] >= margin:
        return Decision(None, 4, scores)
    # 1·2. 차이가 3판 이상이면 높은 쪽.
    for clause, totals in compared:
        if abs(totals["puct"] - totals["gumbel"]) >= margin:
            return Decision(max(totals, key=totals.__getitem__), clause, scores)
    # 3.
    return Decision(DEFAULT_METHOD, 3, scores)


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# --- 실행 -------------------------------------------------------------------


def _set_aside(directory: Path) -> None:
    """기록 없이 체크포인트만 남은 폴더를 비켜 둔다. 지우지 않는다."""
    aside = directory.with_name(f"{directory.name}-stopped-{datetime.now():%Y%m%d-%H%M%S}")
    directory.rename(aside)
    print(f"멈춘 실행을 비켜 두었다: {aside}", file=sys.stderr, flush=True)


def _run_one(
    base: GameSetup,
    method: str,
    simulations: int,
    seed: int,
    *,
    generations: int,
    args: argparse.Namespace,
    grader: Callable[[str, int], Callable[[Path], dict[str, Any]]],
) -> dict[str, Any]:
    setup = run_setup(base, method, simulations, generations=generations)
    name = run_name(method, simulations, seed)
    directory: Path = args.checkpoint_root / name
    if has_checkpoints(directory):
        _set_aside(directory)

    run = start_wandb(
        args.wandb,
        name=f"compare · {method} · {simulations} · s{seed}",
        group=f"{method}-sims{simulations}",
        config={"method": method, "simulations": simulations, "checkpoint_dir": str(directory)},
    )
    timing = TimingLogger(TeeLogger(PrintingLogger(), WandbLogger(run)))
    train_run(
        setup,
        logger=timing,
        generations=generations,
        checkpoint_dir=directory,
        seed=seed,
        device=args.device,
    )

    files = generation_files(directory)
    primary = {
        "generation": generations,
        **grader(PRIMARY_METHOD, PRIMARY_SIMULATIONS)(files[generations])["trials"],
    }
    own = grader(method, simulations)
    secondary = [
        {"generation": generation, **own(file)["trials"]} for generation, file in files.items()
    ]

    metrics: dict[str, float] = {
        "dev/primary": primary["passed"],
        **{f"dev/primary/{s['name']}": s["passed"] for s in primary["strata"]},
        **{f"dev/secondary/g{graded['generation']:04d}": graded["passed"] for graded in secondary},
    }
    run.log(metrics, step=generations)
    run.finish()
    return {
        "method": method,
        "simulations": simulations,
        "seed": seed,
        "generations": generations,
        "checkpoint_dir": str(directory),
        "fingerprint": primary["fingerprint"],
        "primary_judge": {"method": PRIMARY_METHOD, "simulations": PRIMARY_SIMULATIONS},
        "primary": primary,
        "secondary": secondary,
        "generation_seconds": [round(seconds, 3) for seconds in timing.seconds],
    }


def _decide(path: Path) -> int:
    try:
        decision = decide(read_records(path))
    except MissingRecords as error:
        print(f"판단하지 않는다: {error}", file=sys.stderr)
        return 1
    if decision.method is None:
        print(
            f"조항 {decision.clause}: 탐색 {GUARD_SIMULATIONS} 에서 Gumbel 의 주 점수가 PUCT 보다 "
            f"{THRESHOLD}판 이상 낮다. 결과를 보고하고 따로 정한다 (ADR-0009)."
        )
    else:
        print(f"조항 {decision.clause} 에서 정해졌다: {decision.method} (ADR-0009)")
    print(
        json.dumps(
            {"method": decision.method, "clause": decision.clause, "scores": decision.scores},
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="탐색 방식 비교와 선택 규칙 (ADR-0009)")
    parser.add_argument("--decide", action="store_true", help="기록을 읽어 규칙만 실행한다")
    parser.add_argument("--methods", nargs="+", choices=SEARCH_METHODS, default=SEARCH_METHODS)
    parser.add_argument("--simulations", nargs="+", type=int, default=COMPARED_SIMULATIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--generations",
        type=int,
        default=GENERATIONS,
        help="스모크 테스트용. 규칙은 100세대만 본다",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--solution", type=Path, default=SOLUTION_PATH)
    parser.add_argument("--checkpoint-root", type=Path, default=RECORDS.parent)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    args = parser.parse_args(argv)
    if args.decide:
        return _decide(args.records)
    if args.generations < 1 or min(args.simulations) < 1:
        parser.error("--generations 와 --simulations 는 1 이상이다")
    # 짧은 실행이 실험의 기록에 섞이면 그 (방식, 탐색 횟수, 시드)는 다시 돌지 않고 규칙이 멈춘다.
    if args.generations != GENERATIONS and args.records == RECORDS:
        parser.error(f"{GENERATIONS}세대가 아닌 실행은 다른 기록 파일(--records)에 남긴다")

    base = base_setup()
    try:
        # 풀이가 없거나 낡았으면 학습에 시간을 쓰기 전에 멈춘다.
        solution = load_solution_of(base, args.solution)
        trials = cached_dev_trials(solution, args.solution, DEV_CACHE)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    game = solution.game
    assert isinstance(game, Gungi), "나노 군의의 풀이를 받는다"
    mark = fingerprint(game, trials)
    if mark != DEV_TRIAL_FINGERPRINT:
        parser.error(f"연습용 판이 ADR-0009 의 것이 아니다: 지문 {mark}")

    made: dict[tuple[str, int], Callable[[Path], dict[str, Any]]] = {}

    def grader(method: str, simulations: int) -> Callable[[Path], dict[str, Any]]:
        if (method, simulations) not in made:
            made[(method, simulations)] = grade_trials(
                base,
                args.solution,
                simulations=simulations,
                device=args.device,
                trials=trials,
                solution=solution,
                method=method,
            )
        return made[(method, simulations)]

    done = {
        (row["method"], row["simulations"], row["seed"])
        for row in read_records(args.records)
        if row["generations"] == args.generations
    }
    for seed in args.seeds:
        for simulations in args.simulations:
            for method in args.methods:
                if (method, simulations, seed) in done:
                    print(
                        f"끝난 실행이라 건너뛴다: {run_name(method, simulations, seed)}", flush=True
                    )
                    continue
                row = _run_one(
                    base,
                    method,
                    simulations,
                    seed,
                    generations=args.generations,
                    args=args,
                    grader=grader,
                )
                args.records.parent.mkdir(parents=True, exist_ok=True)
                with args.records.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(
                    json.dumps(
                        {k: row[k] for k in ("method", "simulations", "seed")}
                        | {"primary": row["primary"]["passed"]}
                    ),
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
