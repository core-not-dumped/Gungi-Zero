"""나노·미니 군의의 하이퍼파라미터를 Optuna 로 찾는 합성 루트.

uv run python -m scripts.optimize --trials 100      # 작업자 하나. 여러 터미널에서 함께 띄운다
uv run python -m scripts.optimize --report          # 지금까지의 상위 시도
uv run python -m scripts.optimize --game mini-gungi --trials 100   # 미니 (ADR-0010)
uv run python -m scripts.optimize --game mini-gungi --confirm 17 --seed 1   # 다른 시드로 재확인
uv run python -m scripts.optimize --game middle-gungi --panel-checkpoint <세대 파일> --trials 100

`--game` 마다 study·journal·탐색 범위·채점·계산량 기본값이 다르다. 미니는 아래 "미니" 절을,
미들은 그 아래 "미들" 절을 본다.

같은 `--journal` 파일을 쓰는 작업자들은 한 study 를 나눠 한다. `--trials` 는 작업자마다가 아니라
study 전체에서 끝낸(완료와 중단) 시도의 수이고, 함께 돌던 작업자들 때문에 조금 넘을 수 있다.

- 탐색 범위는 `suggest` 에 있고, 근거는 시드 하나의 일변수 실험이다
  (`docs/hyperparameter-search.md`).
- 시도마다의 계산량을 맞춘다: 자가 대국 수 x 탐색 횟수 x 세대 수가 `--budget` 이 되게 세대 수를
  정한다. 학습 스텝은 맞추지 않는다.
- 점수는 연습용 판(`scripts.shared.dev_trials`)의 통과 수다. 계산량의 25·50·75% 에서 보고하고,
  뒤처지는 시도는 중단한다. 마지막 점수는 끝의 체크포인트 셋의 평균이다.
- 시도마다 wandb run 하나를 남긴다. 체크포인트는 마지막 것만 두고 `resume.pt` 도 지운다.

모든 시도의 학습 시드가 같다. 상위 설정은 시드를 바꿔 다시 확인하고, 시험 판은 고른 설정에만 쓴다.

## 미니 (ADR-0010)

- 탐색 방식은 `MINI_METHOD`(티켓 01 의 짧은 학습에서 확인한 것)이다. 고르는 값은 lr, 세대당 학습
  스텝, 학습 탐색 횟수, 세대당 판 수, 버퍼, 신경망이다. Gumbel 이면 자가 대국의 초기 국면 시작
  비율과 c_scale 을, PUCT 면 c_puct·ε 를 더한다. 배치와 평가의 값은 고정이다.
- 점수는 연습 시작 판 50개에서 상대 패널(`scripts.shared.panel`)과 둔 승점의 합이다(최대 500).
  중간 보고(25·50·75%)는 신경망이 아닌 네 상대(랜덤 AI, 탐색 AI 깊이 1·2·3, 최대 400)로만 매긴다 —
  다섯 번째 상대(신경망)는 한 판씩 두어 느리다. 마지막 점수는 끝의 체크포인트 셋에서 패널 전체의
  평균이다.
- study 에 패널의 지문·방식·학습 시드를 남기고, 다르면 멈춘다. 패널은 Optuna 를 시작한 뒤 바꾸지
  않는다.
- `--confirm <시도 번호>…` 는 끝난 시도의 값을 `--seed`(원래 study 와 달라야 한다)로 다시 학습해
  `<study>-confirm` 에 적는다. 중간에 중단하지 않는다. 번호를 터미널마다 하나씩 주면 함께 돈다.
  재확인은 시드 하나로 시도마다 한 번이다. `--report` 는 원래 점수와 재확인 점수의 평균을 높은
  순으로 덧붙인다. 상위 3개가 다 끝난 뒤 평균이 가장 높은 설정을 사람이 고른다 (ADR-0010).

## 미들 (ADR-0013)

미니와 같은 방식(Gumbel, 상대 패널 승점, `--confirm`)이다. 다른 점:

- 신경망은 10x128 로 고정이라 `network` 를 고르지 않고, Gumbel 의 후보 수(`considered`, 8·16·32),
  가중치 감쇠(1e-5~1e-3), 가중치 평균(M7, 0·0.99·0.999)을 더 고른다. 학습률은 1e-4~1e-3, 탐색
  횟수는 64~300, 버퍼는 10~100 세대다 (분기·신경망·판 길이가 미니와 달라서)다.
  후보 수는 평균 합법수가 미니 14.7, 미들 43.8 이라서다 (스펙). 배치는 256 고정이다.
- 자가 대국은 Rust 로 둔다(`self_play_engine="rust"`, ADR-0012). Rust 모듈이 없으면 학습이 멈춘다.
- 상대 패널의 다섯 번째 상대(짧게 학습한 세대)는 아직 없어 `--panel-checkpoint` 가 필수다. 이것을
  정하고 Optuna 를 시작하면 바꾸지 않는다(지문이 study 에 남는다). 탐색 AI 깊이 3 을 뺄지는 측정해
  정한다(스펙). 빼면 `scripts.shared.players.SEARCH_DEPTHS` 와 함께 ADR 에 이유를 적는다.
- 정책 출력의 모양은 `--policy-head planes|products` 로 정하고 study 에 남겨, 다르면 멈춘다.
- 채점은 미니처럼 25·50·75% 에서 값싼 상대(랜덤 AI·탐색 AI)로 해 뒤처지면 끊는다(ADR-0013 §10).
  마지막 점수는 마지막 세대 하나를 시작 판 `MIDDLE_PANEL_OPENINGS` 개(상대마다 60판)로 채점한다.
  전체 패널은 시작 판 50개에 약 55분이라 줄였다(§8).
- 채점은 상대별로 프로세스 `--score-workers`(기본 2)개에 나눠 함께 돌고, 탐색 AI 의 수는 Rust 로
  구한다(`--search-engine`, Python 과 같은 수). 터미널은 둘이고 자가 대국 작업자는 터미널마다
  둘이다 (ADR-0013 §9).
"""

from __future__ import annotations

import argparse
import gc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import optuna
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from ai.checkpoint import checkpoint_path
from scripts.shared.dev_trials import DEV_CACHE, cached_dev_trials
from scripts.shared.grading import grade_trials
from scripts.shared.loggers import WANDB_PROJECT, PrintingLogger, TeeLogger, WandbLogger
from scripts.shared.overrides import apply_overrides
from scripts.shared.panel import (
    CHEAP_OPPONENTS,
    MINI_PANEL,
    PANEL_OPPONENTS,
    Panel,
    file_sha256,
    panel_scorer,
)
from scripts.shared.players import SEARCH_ENGINES
from scripts.shared.setups import SETUPS, GameSetup
from scripts.shared.solution import SOLUTION_PATH, load_solution_of
from scripts.shared.training import CHECKPOINT_ROOT
from scripts.shared.training import run as train_run

GAME = "nano-gungi"
MINI = "mini-gungi"
MIDDLE = "middle-gungi"
GAMES = (GAME, MINI, MIDDLE)
# git 에 넣지 않는다.
JOURNAL_PATH = Path("optuna/nano.journal")
STUDY_NAME = "nano-optuna"
MINI_JOURNAL_PATH = Path("optuna/mini.journal")
MINI_STUDY_NAME = "mini-optuna"
MIDDLE_JOURNAL_PATH = Path("optuna/middle.journal")
MIDDLE_STUDY_NAME = "middle-optuna"
# 폴더와 wandb run 이름에 쓰는 게임 이름.
RUN_PREFIXES = {MINI: "mini", MIDDLE: "middle"}
MINI_BUFFER_RANGE = (5, 40)
MINI_LEARNING_RATE_RANGE = (1e-4, 3e-3)
MINI_SIMULATIONS_RANGE = (32, 200)
# 미들은 분기가 3배(43.8 vs 14.7)라 탐색을 늘리고, 신경망이 커서(10x128) 학습률 상한을 낮춘다.
MIDDLE_LEARNING_RATE_RANGE = (1e-4, 1e-3)
MIDDLE_SIMULATIONS_RANGE = (64, 300)
MIDDLE_WEIGHT_DECAY_RANGE = (1e-5, 1e-3)
# 세대 수. **잠정**: 상한은 샘플 한 건의 메모리를 재고 다시 정한다 (티켓 04).
MIDDLE_BUFFER_RANGE = (10, 100)
# Gumbel 의 후보 수 (스펙).
MIDDLE_CONSIDERED = (8, 16, 32)
# 미니의 자가 대국 탐색 방식. 4단계가 고르고 티켓 01 의 짧은 학습이 미니에서 확인했다 (ADR-0010).
MINI_METHOD = "gumbel"
# 미니 시도의 자가 대국 작업자 프로세스 수. 티켓 01 의 측정에서 2·4·8 의 속도가 같았고, 프로세스
# 하나가 메모리를 2~3GB 약속해 터미널마다 4개면 터미널 넷이 32GB 컴퓨터의 한도를 채웠다.
MINI_SELF_PLAY_WORKERS = 2
# 미니 시도마다의 자가 대국 탐색 횟수의 합. **잠정**: 티켓 01 짧은 학습(ADR-0011 배치)의 Gumbel
# 마지막 10세대 평균 45초(탐색 100)로 학습 약 75분 + 채점 = 시도 하나 약 1.5시간인
# 100세대 x 100판 x 100회다. 터미널 4개가 함께 돌면 세대가 느려지므로, 시작한 뒤 첫 시도의 시간을
# 보고 다시 정한다.
MINI_BUDGET = 1_000_000
# 미들 시도마다의 자가 대국 탐색 횟수의 합. 미니와 같다. 2026-12-04 에 재 보니 (Rust, 작업자 2,
# 학습 스텝은 세대마다 고정) 판 100·탐색 100 이 세대당 40초(100세대, 약 67분), 판 300·탐색 300 이
# 190초(11세대, 약 35분)다. 최대 메모리는 3.8~4.3GB 였다(버퍼가 차기 전).
MIDDLE_BUDGET = 1_000_000
# 미들 시도의 작업자 수. 터미널 둘이 함께 돈다. 버퍼가 가득 차면 터미널마다 최대 약 9GB 이고 셋은
# 32GB 의 한도를 넘을 수 있다. 1 이 2 보다 빨랐다(`MIDDLE_GUNGI_TRAINING.self_play_workers`).
MIDDLE_SELF_PLAY_WORKERS = 1
# 채점의 프로세스 수. 상대마다 나눠 함께 채점한다 (`panel_scorer`). 미들(시작 판 30개)은 작업자 3이
# 382초·최대 12.4GB, 2가 619초·9.1GB 였고 승점은 같았다 (2026-12-04). 터미널 둘이 함께 돌아 메모리가
# 더 위험하므로 2 다. 프로세스마다 torch·CUDA·평가 캐시가 따로 든다. 미니는 채점이 짧아 하나다.
MIDDLE_SCORE_WORKERS = 2
MINI_SCORE_WORKERS = 1
# 미들 상대 패널의 시작 판 수(상대마다 두 배 판). 50개면 100판 채점에 약 55분(2026-12-04, 탐색 AI
# 깊이 2·3 이 각 15·20분)이라 30개로 줄였다. 패널 지문은 시작 판을 포함하므로 study 에 남는다.
MIDDLE_PANEL_OPENINGS = 30
# 시도마다의 자가 대국 탐색 횟수의 합. 튜닝의 기준 설정(200판 x 100회 x 100세대)의 두 배다.
BUDGET = 4_000_000
# 세대가 너무 적으면 학습이라 할 수 없다.
MINIMUM_GENERATIONS = 4
NETWORKS = {"4x64": (4, 64), "6x64": (6, 64), "6x96": (6, 96)}
# 중간 중단: 이만큼 끝난 시도가 쌓인 뒤부터, 같은 지점의 중앙값보다 낮으면 중단한다.
PRUNER_STARTUP_TRIALS = 8
# 미니는 이틀을 혼자 돈다. 어떤 오류든(메모리, 작업자 프로세스, wandb 통신) 그 시도만 실패로 둔다.
MINI_CAUGHT = (Exception,)
# 한 작업자에서 이만큼 잇달아 실패하면 설정이 아니라 실행 환경의 문제로 보고 멈춘다.
FAILURES_IN_A_ROW = 3
# 다른 시드로 재확인하는 상위 시도의 수 (ADR-0010).
CONFIRMED_TOP = 3
# 처음에 시험해 보는 설정. 일변수 실험에서 좋았던 값을 합친 것과, 지금 설정에 가까운 것.
FIRST_TRIALS: tuple[dict[str, Any], ...] = (
    {
        "buffer_generations": 50,
        "episodes_per_generation": 400,
        "simulations": 100,
        "steps_per_generation": 50,
        "learning_rate": 3e-4,
        "c_puct": 1.25,
        "exploration_moves": 4,
        "dirichlet_epsilon": 0.25,
        "dirichlet_alpha": 1.09,
        "network": "4x64",
    },
    {
        "buffer_generations": 20,
        "episodes_per_generation": 200,
        "simulations": 100,
        "steps_per_generation": 150,
        "learning_rate": 1e-3,
        "c_puct": 1.25,
        "exploration_moves": 4,
        "dirichlet_epsilon": 0.25,
        "dirichlet_alpha": 1.09,
        "network": "4x64",
    },
)


def suggest(trial: optuna.trial.BaseTrial) -> dict[str, float]:
    """시도의 값을 고른다. `scripts.shared.overrides` 의 이름으로 돌려준다."""
    values: dict[str, float] = {
        "buffer_generations": trial.suggest_int("buffer_generations", 20, 80),
        "episodes_per_generation": trial.suggest_int("episodes_per_generation", 200, 600, step=50),
        "simulations": trial.suggest_int("simulations", 100, 300, step=25),
        "steps_per_generation": trial.suggest_int("steps_per_generation", 25, 150, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True),
        "c_puct": trial.suggest_float("c_puct", 1.0, 3.0),
        "exploration_moves": trial.suggest_int("exploration_moves", 0, 10),
        "dirichlet_epsilon": trial.suggest_float("dirichlet_epsilon", 0.15, 0.35),
        "dirichlet_alpha": trial.suggest_float("dirichlet_alpha", 0.5, 2.0, log=True),
    }
    blocks, channels = NETWORKS[trial.suggest_categorical("network", list(NETWORKS))]
    return {**values, "blocks": blocks, "channels": channels}


MINI_FIRST_TRIALS: tuple[dict[str, Any], ...] = (
    # 옮겨 온 값 (2026-12-02 에 바꾸기 전의 `MINI_GUNGI_*`, `GUMBEL`).
    {
        "simulations": 100,
        "steps_per_generation": 200,
        "learning_rate": 1e-3,
        "episodes_per_generation": 100,
        "buffer_generations": 10,
        "network": "4x64",
    },
)
# 방식마다 처음 설정에 더하는 값.
_MINI_FIRST_BY_METHOD: dict[str, dict[str, float]] = {
    "gumbel": {"initial_start_fraction": 0.25, "c_scale": 0.1},
    "puct": {"c_puct": 1.25, "dirichlet_epsilon": 0.25},
}


def suggest_mini(
    trial: optuna.trial.BaseTrial, method: str = MINI_METHOD, game: str = MINI
) -> dict[str, Any]:
    """미니 시도의 값 (ADR-0010). 범위는 옮겨 온 값(lr 1e-3, 스텝 200, 탐색 100, 판 100, 버퍼 10,
    4x64)을 두고 나노의 범위(`docs/hyperparameter-search.md`)에서 넓혔다. 나노 t056 의 lr 1e-3 이
    범위 끝이었다. 탐색의 아래 끝 32 는 나노의 상위 설정이 범위 아래에 몰렸고 4단계의 Gumbel 이 32
    에서도 강했기 때문이다. c_scale 은 mctx 기본 0.1 과 논문의 1.0 을 안에 둔다.
    미들은 신경망 크기를 고르지 않고(10x128), Gumbel 의 후보 수를 고른다."""
    # 미들은 한 판이 길어(랜덤 대국 길이 중앙값 89수) 버퍼를 더 넓게 본다. 상한은 메모리로 정한다.
    middle = game == MIDDLE
    buffer_range = MIDDLE_BUFFER_RANGE if middle else MINI_BUFFER_RANGE
    rate_range = MIDDLE_LEARNING_RATE_RANGE if middle else MINI_LEARNING_RATE_RANGE
    simulations_range = MIDDLE_SIMULATIONS_RANGE if middle else MINI_SIMULATIONS_RANGE
    values: dict[str, Any] = {
        "method": method,
        "learning_rate": trial.suggest_float("learning_rate", *rate_range, log=True),
        "steps_per_generation": trial.suggest_int("steps_per_generation", 50, 400, log=True),
        "simulations": trial.suggest_int("simulations", *simulations_range, step=4),
        "episodes_per_generation": trial.suggest_int("episodes_per_generation", 50, 300, step=50),
        "buffer_generations": trial.suggest_int("buffer_generations", *buffer_range),
    }
    if method == "gumbel":
        values["initial_start_fraction"] = trial.suggest_float("initial_start_fraction", 0.1, 0.9)
        values["c_scale"] = trial.suggest_float("c_scale", 0.03, 1.0, log=True)
        if game == MIDDLE:
            values["considered"] = trial.suggest_categorical("considered", list(MIDDLE_CONSIDERED))
    if method == "puct":
        values["c_puct"] = trial.suggest_float("c_puct", 1.0, 3.0)
        values["dirichlet_epsilon"] = trial.suggest_float("dirichlet_epsilon", 0.15, 0.35)
    if middle:
        values["weight_decay"] = trial.suggest_float(
            "weight_decay", *MIDDLE_WEIGHT_DECAY_RANGE, log=True
        )
        return values
    blocks, channels = NETWORKS[trial.suggest_categorical("network", list(NETWORKS))]
    return {**values, "blocks": blocks, "channels": channels}


def first_trials(game: str, method: str = MINI_METHOD) -> tuple[dict[str, Any], ...]:
    if game == GAME:
        return FIRST_TRIALS
    first = tuple({**params, **_MINI_FIRST_BY_METHOD[method]} for params in MINI_FIRST_TRIALS)
    if game == MIDDLE:
        # 신경망은 고정이고, 후보 수는 미니의 16 이다.
        # 가중치 감쇠는 지금 값 1e-4 다. 학습 방법 M1~M7 은 고르지 않고 항상 켠다.
        extra = {"weight_decay": 1e-4}
        if method == "gumbel":
            extra["considered"] = 16
        return tuple(
            {**{k: v for k, v in params.items() if k != "network"}, **extra} for params in first
        )
    return first


def generations_for(budget: int, episodes: float, simulations: float) -> int:
    """계산량 `budget` 을 쓰는 세대 수."""
    return max(MINIMUM_GENERATIONS, round(budget / (episodes * simulations)))


def report_schedule(generations: int) -> tuple[int, list[tuple[int, int]], list[int]]:
    """`(저장 간격, [(백분율, 보고하는 세대)], 마지막 점수를 내는 세대들)`. 모두 저장하는 세대다."""
    every = max(1, generations // 20)
    reports = [
        (percent, max(every, round(generations * percent / 100 / every) * every))
        for percent in (25, 50, 75)
    ]
    saved = [g for g in range(every, generations + 1, every)]
    if saved[-1] != generations:
        saved.append(generations)
    return every, reports, saved[-3:]


def open_storage(path: Path) -> JournalStorage:
    """작업자들이 함께 쓰는 파일 저장소. Windows 에는 심볼릭 링크 잠금이 안 되어 열기 잠금이다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def enqueue_first_trials(
    study: optuna.Study, journal: Path, trials: Sequence[Mapping[str, Any]] = FIRST_TRIALS
) -> None:
    """`FIRST_TRIALS` 를 study 에 한 번만 넣는다. 함께 시작한 작업자들이 서로 보기 전에 넣으면 같은
    설정이 두 번 돌아, 잠그고 확인한다.
    """
    lock = JournalFileOpenLock(f"{journal}.first-trials")
    lock.acquire()
    try:
        for params in trials:
            study.enqueue_trial(dict(params), skip_if_exists=True)
    finally:
        lock.release()


def start_wandb(mode: Literal["online", "offline", "disabled"], study: str) -> Any:
    """wandb run 을 연다. torch 처럼 무거워 쓸 때 import 한다."""
    import wandb

    return wandb.init(
        project=WANDB_PROJECT, job_type="optuna", group=study, mode=mode, reinit="finish_previous"
    )


def run_name(number: int, params: Mapping[str, Any], prefix: str = "mini") -> str:
    # c_puct 와 temperature 수를 함께 고르는 것은 나노뿐이다.
    if "exploration_moves" not in params:
        gumbel = ""
        if "c_scale" in params:
            gumbel = f" 시작{params['initial_start_fraction']:.2f} c{params['c_scale']:.2g}"
        if "considered" in params:
            gumbel += f" 후보{params['considered']}"
        network = f" · {params['network']}" if "network" in params else ""
        return (
            f"{prefix} t{number:03d} · 버퍼{params['buffer_generations']}"
            f" 판{params['episodes_per_generation']} 탐색{params['simulations']}"
            f" 스텝{params['steps_per_generation']} lr{params['learning_rate']:.2g}{gumbel}"
            f"{network}"
        )
    return (
        f"t{number:03d} · 버퍼{params['buffer_generations']}"
        f" 판{params['episodes_per_generation']} 탐색{params['simulations']}"
        f" 스텝{params['steps_per_generation']} · {params['network']}"
    )


def _keep_final_checkpoint(directory: Path) -> None:
    """시도마다 파일이 쌓이지 않게 마지막 체크포인트만 둔다. 시도는 이어 학습하지 않는다."""
    for file in sorted(directory.glob("generation-*.pt"))[:-1]:
        file.unlink()
    (directory / "resume.pt").unlink(missing_ok=True)


class _Reporting:
    """학습 기록을 넘기면서, 보고하는 세대에서 채점해 Optuna 에 알리고 뒤처지면 중단한다."""

    def __init__(
        self,
        logger: TeeLogger,
        trial: optuna.Trial,
        reports: Mapping[int, int],
        score: Callable[[int], float],
        metric: str = "dev/passed_so_far",
    ) -> None:
        self._logger = logger
        self._trial = trial
        # 세대 → 백분율.
        self._reports = {generation: percent for percent, generation in reports.items()}
        self._score = score
        self._metric = metric

    def config(self, values: Mapping[str, Any]) -> None:
        self._logger.config(values)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        percent = self._reports.get(step)
        if percent is None:
            self._logger.log(metrics, step)
            return
        # 체크포인트는 기록보다 먼저 저장된다.
        passed = self._score(step)
        self._logger.log({**metrics, self._metric: passed}, step)
        self._trial.report(passed, percent)
        if self._trial.should_prune():
            raise optuna.TrialPruned(f"{percent}% 에서 {passed}")


def _objective(
    args: argparse.Namespace, solution: Any, trials: Any
) -> Callable[[optuna.Trial], float]:
    def objective(trial: optuna.Trial) -> float:
        overrides = suggest(trial)
        generations = generations_for(
            args.budget, overrides["episodes_per_generation"], overrides["simulations"]
        )
        every, reports, final = report_schedule(generations)
        setup: GameSetup = apply_overrides(SETUPS[GAME], {**overrides, "checkpoint_every": every})
        started = datetime.now()
        directory = args.checkpoint_root / f"t{trial.number:03d}-{started:%Y%m%d-%H%M%S}"
        trial.set_user_attr("generations", generations)
        trial.set_user_attr("checkpoint_dir", str(directory))

        wandb_run = start_wandb(args.wandb, args.study)
        wandb_run.name = run_name(trial.number, trial.params)
        logger = TeeLogger(PrintingLogger(), WandbLogger(wandb_run))
        try:
            logger.config(
                {
                    "trial": trial.number,
                    "params": dict(trial.params),
                    "budget": args.budget,
                    "checkpoint_dir": str(directory),
                }
            )
            grade = grade_trials(
                setup,
                args.solution,
                simulations=setup.evaluation_simulations,
                device=args.device,
                trials=trials,
                solution=solution,
            )

            def score(generation: int) -> float:
                return grade(checkpoint_path(directory, generation))["trials"]["passed"]

            train_run(
                setup,
                logger=_Reporting(logger, trial, dict(reports), score),
                generations=generations,
                checkpoint_dir=directory,
                seed=args.seed,
                device=args.device,
            )
            scores = [score(generation) for generation in final]
            value = sum(scores) / len(scores)
            logger.log({"dev/passed": value, "dev/passed_last": scores[-1]}, step=generations)
            wandb_run.summary["dev/passed"] = value
            return value
        except optuna.TrialPruned:
            wandb_run.summary["pruned"] = True
            raise
        finally:
            _keep_final_checkpoint(directory)
            wandb_run.finish()
            # 다음 시도가 쓸 GPU 메모리를 돌려놓는다.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return objective


def _mini_objective(
    args: argparse.Namespace, score: Callable[[Path, str, Sequence[str]], Mapping[str, float]]
) -> Callable[[optuna.Trial], float]:
    """미니의 시도: 상대 패널 승점으로 채점한다 (ADR-0010). 나머지는 나노의 시도와 같다."""

    def objective(trial: optuna.Trial) -> float:
        # 재확인 시도는 넣을 때 정한 시드로 학습한다.
        seed = trial.user_attrs.get("seed", args.seed)
        overrides = suggest_mini(trial, args.method, args.game)
        generations = generations_for(
            args.budget, overrides["episodes_per_generation"], overrides["simulations"]
        )
        every, reports, final = report_schedule(generations)
        # M6: 학습률은 시도의 세대 수에 걸쳐 끝 값까지 내린다.
        overrides = {**overrides, "learning_rate_decay_generations": generations}
        if args.game == MIDDLE:
            # 마지막 점수는 마지막 세대 하나만 채점한다. 전체 패널은 미니보다 비싸다 (ADR-0013 §8).
            final = final[-1:]
        if args.policy_head:
            overrides = {**overrides, "policy_head": args.policy_head}
        setup = apply_overrides(SETUPS[args.game], {**overrides, "checkpoint_every": every})
        training = replace(setup.training, self_play_workers=args.self_play_workers)
        if args.game == MIDDLE:
            training = replace(training, self_play_engine="rust")
        setup = replace(setup, training=training)
        started = datetime.now()
        # 재확인 study 의 번호는 따로 매겨져, 폴더와 run 이름에 원래 번호와 시드를 쓴다.
        source = trial.user_attrs.get("source")
        label = f"t{trial.number:03d}" if source is None else f"confirm-t{source:03d}-seed{seed}"
        prefix = RUN_PREFIXES[args.game]
        directory = args.checkpoint_root / f"{prefix}-{label}-{started:%Y%m%d-%H%M%S}"
        trial.set_user_attr("generations", generations)
        trial.set_user_attr("checkpoint_dir", str(directory))

        wandb_run = start_wandb(args.wandb, trial.study.study_name)
        name = run_name(trial.number, trial.params, prefix)
        if source is not None:
            name = f"재확인 시드{seed} · {run_name(source, trial.params, prefix)}"
        wandb_run.name = name
        logger = TeeLogger(PrintingLogger(), WandbLogger(wandb_run))

        def cheap(generation: int) -> float:
            path = checkpoint_path(directory, generation)
            return score(path, args.method, CHEAP_OPPONENTS)["total"]

        try:
            logger.config(
                {
                    "trial": trial.number,
                    "params": dict(trial.params),
                    "method": args.method,
                    "seed": seed,
                    "budget": args.budget,
                    "checkpoint_dir": str(directory),
                }
            )
            train_run(
                setup,
                logger=_Reporting(logger, trial, dict(reports), cheap, "panel/cheap_so_far"),
                generations=generations,
                checkpoint_dir=directory,
                seed=seed,
                device=args.device,
            )
            results = [
                score(checkpoint_path(directory, generation), args.method, PANEL_OPPONENTS)
                for generation in final
            ]
            value = sum(result["total"] for result in results) / len(results)
            last = {f"panel/{name}": points for name, points in results[-1].items()}
            logger.log({"panel/points": value, **last}, step=generations)
            wandb_run.summary["panel/points"] = value
            return value
        except optuna.TrialPruned:
            wandb_run.summary["pruned"] = True
            raise
        finally:
            _keep_final_checkpoint(directory)
            wandb_run.finish()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return objective


def stop_after_failures() -> Callable[[optuna.Study, optuna.trial.FrozenTrial], None]:
    """실패가 `FAILURES_IN_A_ROW` 번 이어지면 이 작업자를 멈추는 콜백."""
    failures = 0

    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        nonlocal failures
        failures = failures + 1 if trial.state is optuna.trial.TrialState.FAIL else 0
        if failures >= FAILURES_IN_A_ROW:
            study.stop()

    return callback


def confirm_study_name(study: str) -> str:
    return f"{study}-confirm"


def confirmation_report(source: optuna.Study, confirmation: optuna.Study) -> str:
    """재확인한 시도마다 원래 점수와 다른 시드 점수의 평균. 평균이 높은 순서이고, 동점이면 원래
    점수가 높은 것이 앞이다 (ADR-0010 의 선택 규칙)."""
    scores: dict[int, list[tuple[int, float]]] = {}
    for trial in confirmation.trials:
        if trial.state is optuna.trial.TrialState.COMPLETE and trial.value is not None:
            number = trial.user_attrs["source"]
            if number not in scores:
                first = source.trials[number].value
                assert first is not None
                scores[number] = [(source.user_attrs["seed"], first)]
            scores[number].append((trial.user_attrs["seed"], trial.value))

    def rank(number: int) -> tuple[float, float]:
        values = [value for _, value in scores[number]]
        return sum(values) / len(values), values[0]

    lines = ["재확인 (평균 점수 순)"]
    for number in sorted(scores, key=rank, reverse=True):
        each = ", ".join(f"시드 {seed}: {value:.1f}" for seed, value in scores[number])
        lines.append(f"t{number:03d} 평균 {rank(number)[0]:.1f} ({each})")
    done = source.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    top = sorted(done, key=lambda t: t.value or 0, reverse=True)[:CONFIRMED_TOP]
    missing = sorted(trial.number for trial in top if trial.number not in scores)
    if missing:
        names = ", ".join(f"t{number:03d}" for number in missing)
        lines.append(f"상위 {CONFIRMED_TOP}개 중 재확인이 끝나지 않은 시도: {names}")
    return "\n".join(lines)


def report(study: optuna.Study, top: int = 10) -> str:
    """상태별 시도 수와 점수가 높은 시도들."""
    counts: dict[str, int] = {}
    for trial in study.trials:
        counts[trial.state.name] = counts.get(trial.state.name, 0) + 1
    lines = [f"시도 {len(study.trials)}개 {counts}"]
    done = [t for t in study.trials if t.state is optuna.trial.TrialState.COMPLETE]
    for trial in sorted(done, key=lambda t: t.value or 0, reverse=True)[:top]:
        values = ", ".join(
            f"{name}={value:.3g}" if isinstance(value, float) else f"{name}={value}"
            for name, value in trial.params.items()
        )
        generations = trial.user_attrs.get("generations")
        lines.append(f"t{trial.number:03d} {trial.value:.1f} (세대 {generations}): {values}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optuna 로 하이퍼파라미터를 찾는다")
    parser.add_argument("--game", choices=GAMES, default=GAME)
    parser.add_argument("--study", help=f"기본은 {STUDY_NAME}, 미니는 {MINI_STUDY_NAME}")
    parser.add_argument(
        "--journal", type=Path, help=f"기본은 {JOURNAL_PATH}, 미니는 {MINI_JOURNAL_PATH}"
    )
    parser.add_argument("--trials", type=int, default=100, help="study 전체에서 끝낼 시도 수")
    parser.add_argument(
        "--budget",
        type=int,
        help=f"시도마다의 자가 대국 탐색 횟수. 기본은 나노 {BUDGET}, 미니 {MINI_BUDGET}",
    )
    parser.add_argument(
        "--method", choices=("puct", "gumbel"), default=MINI_METHOD, help="미니의 자가 대국 방식"
    )
    parser.add_argument(
        "--panel-checkpoint",
        type=Path,
        help="미니 상대 패널의 다섯 번째 상대. 기본은 ADR-0010 의 것",
    )
    parser.add_argument("--seed", type=int, default=0, help="학습의 시드")
    parser.add_argument(
        "--self-play-workers",
        type=int,
        help="미니·미들: 시도마다의 자가 대국 작업자 프로세스 수 (두는 수는 같다). "
        f"기본은 미니 {MINI_SELF_PLAY_WORKERS}, 미들 {MIDDLE_SELF_PLAY_WORKERS}",
    )
    parser.add_argument(
        "--score-workers",
        type=int,
        help="미니·미들: 채점을 상대별로 나눠 함께 돌리는 프로세스 수 (승점은 같다). "
        f"기본은 미니 {MINI_SCORE_WORKERS}, 미들 {MIDDLE_SCORE_WORKERS}. "
        "프로세스마다 메모리가 든다",
    )
    parser.add_argument(
        "--search-engine",
        choices=SEARCH_ENGINES,
        help="미니·미들: 채점 상대인 탐색 AI 를 계산하는 쪽 (같은 수를 둔다). 기본은 미니 python, "
        "미들 rust 다. rust 는 `scripts.build_rust` 로 빌드한 모듈이 있어야 한다",
    )
    parser.add_argument(
        "--policy-head",
        choices=("flat", "planes", "products"),
        help="미들: 정책 출력의 모양. 주지 않으면 게임의 기본이다 (ADR-0013)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--solution", type=Path, default=SOLUTION_PATH)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT / "optuna")
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="online")
    parser.add_argument("--report", action="store_true", help="실험하지 않고 상위 시도를 찍는다")
    parser.add_argument(
        "--confirm",
        type=int,
        nargs="+",
        metavar="TRIAL",
        help="미니: 이 번호의 끝난 시도를 --seed 로 다시 학습한다",
    )
    args = parser.parse_args(argv)
    mini = args.game in (MINI, MIDDLE)
    defaults = {
        GAME: (STUDY_NAME, JOURNAL_PATH, BUDGET, MINI_SELF_PLAY_WORKERS),
        MINI: (MINI_STUDY_NAME, MINI_JOURNAL_PATH, MINI_BUDGET, MINI_SELF_PLAY_WORKERS),
        MIDDLE: (
            MIDDLE_STUDY_NAME,
            MIDDLE_JOURNAL_PATH,
            MIDDLE_BUDGET,
            MIDDLE_SELF_PLAY_WORKERS,
        ),
    }[args.game]
    args.study = args.study or defaults[0]
    args.journal = args.journal or defaults[1]
    args.budget = args.budget or defaults[2]
    if args.self_play_workers is None:
        args.self_play_workers = defaults[3]
    if args.score_workers is None:
        args.score_workers = MIDDLE_SCORE_WORKERS if args.game == MIDDLE else MINI_SCORE_WORKERS
    if args.search_engine is None:
        args.search_engine = "rust" if args.game == MIDDLE else "python"
    if min(args.trials, args.budget, args.self_play_workers, args.score_workers) < 1:
        parser.error("--trials, --budget, --self-play-workers, --score-workers 는 1 이상이다")
    if args.confirm and not mini:
        parser.error("--confirm 은 미니와 미들에만 있다")
    if args.policy_head and args.game != MIDDLE:
        parser.error("--policy-head 는 미들에만 있다")

    storage = open_storage(args.journal)
    if args.report:
        study = optuna.load_study(study_name=args.study, storage=storage)
        print(report(study))
        name = confirm_study_name(args.study)
        if name in optuna.get_all_study_names(storage):
            confirmation = optuna.load_study(study_name=name, storage=storage)
            print(confirmation_report(study, confirmation))
        return 0
    if args.confirm:
        return _confirm_mini(parser, args, storage)
    study = optuna.create_study(
        study_name=args.study,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        # 함께 도는 작업자가 같은 곳을 고르지 않게, 돌고 있는 시도를 나쁜 결과로 친다.
        sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=PRUNER_STARTUP_TRIALS),
    )
    # 계산량이 다른 시도는 한 study 에서 견줄 수 없다.
    study_budget = study.user_attrs.get("budget")
    if study_budget is None:
        study.set_user_attr("budget", args.budget)
    elif study_budget != args.budget:
        parser.error(f"이 study 의 --budget 은 {study_budget} 이다")
    if mini:
        return _optimize_mini(parser, args, study)
    enqueue_first_trials(study, args.journal)

    try:
        solution = load_solution_of(SETUPS[GAME], args.solution)
        trials = cached_dev_trials(solution, args.solution, DEV_CACHE)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    if len(study.get_trials(deepcopy=False, states=finished)) < args.trials:
        study.optimize(
            _objective(args, solution, trials),
            callbacks=[
                optuna.study.MaxTrialsCallback(args.trials, states=finished),
                stop_after_failures(),
            ],
            # GPU 메모리 부족 같은 실패는 그 시도만 실패로 두고 이어 간다.
            catch=(RuntimeError,),
        )
    print(report(study))
    return 0


def _panel_scorer(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[str, Callable[[Path, str, Sequence[str]], Mapping[str, float]]]:
    setup = SETUPS[args.game]
    if args.panel_checkpoint is None:
        if args.game == MIDDLE:
            parser.error("미들 상대 패널의 짧게 학습한 세대를 --panel-checkpoint 로 준다")
        panel = MINI_PANEL
    elif args.game == MINI:
        panel = Panel(
            args.panel_checkpoint, MINI_PANEL.checkpoint_method, MINI_PANEL.checkpoint_sha256
        )
    else:
        # 새 패널이라 파일의 sha256 이 지문이 된다. 탐색 방식은 학습한 방식(`--method`)이다.
        try:
            panel = Panel(args.panel_checkpoint, args.method, file_sha256(args.panel_checkpoint))
        except OSError as error:
            parser.error(str(error))
    try:
        return panel_scorer(
            setup,
            panel,
            simulations=setup.evaluation_simulations,
            device=args.device,
            workers=args.score_workers,
            search_engine=args.search_engine,
            **({"openings": MIDDLE_PANEL_OPENINGS} if args.game == MIDDLE else {}),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


def training_methods(game: str, method: str) -> str:
    """시도가 쓰는 학습 방법 M1~M7 의 값과 계산 정밀도(학습률을 내리는 세대 수는 시도마다 정한다). study 에
    남겨, 방법이 다른 시도를 한 study 에서 견주지 않게 한다."""
    training = apply_overrides(SETUPS[game], {"method": method}).training
    names = (
        "soft_policy_weight",
        "opponent_policy_weight",
        "short_value_weight",
        "short_value_horizons",
        "value_mix",
        "surprise_fraction",
        "learning_rate_final_fraction",
        "weight_average_decay",
        "precision",
    )
    return ", ".join(f"{name}={getattr(training, name)}" for name in names)


def _keep_the_same(
    parser: argparse.ArgumentParser, study: optuna.Study, values: Mapping[str, Any]
) -> None:
    """study 에 처음 값을 남기고, 다음부터 다르면 멈춘다. 다른 값의 시도는 한 study 에서 견줄 수
    없다."""
    for name, value in values.items():
        saved = study.user_attrs.get(name)
        if saved is None:
            study.set_user_attr(name, value)
        elif saved != value:
            parser.error(f"study {study.study_name} 의 {name} 은 {saved} 이다 (지금 {value})")


def _optimize_mini(
    parser: argparse.ArgumentParser, args: argparse.Namespace, study: optuna.Study
) -> int:
    fingerprint, score = _panel_scorer(parser, args)
    fixed = {
        "panel": fingerprint,
        "method": args.method,
        "seed": args.seed,
        "training_methods": training_methods(args.game, args.method),
    }
    if args.policy_head:
        fixed["policy_head"] = args.policy_head
    _keep_the_same(parser, study, fixed)
    enqueue_first_trials(study, args.journal, first_trials(args.game, args.method))
    torch.set_num_threads(1)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    if len(study.get_trials(deepcopy=False, states=finished)) < args.trials:
        study.optimize(
            _mini_objective(args, score),
            callbacks=[
                optuna.study.MaxTrialsCallback(args.trials, states=finished),
                stop_after_failures(),
            ],
            catch=MINI_CAUGHT,
        )
    print(report(study))
    return 0


def _confirm_mini(
    parser: argparse.ArgumentParser, args: argparse.Namespace, storage: JournalStorage
) -> int:
    """`args.confirm` 의 시도를 다른 시드로 다시 돌린다. 작업자마다 넣은 수만큼만 돌려, 함께 도는
    작업자가 있어도 새 값을 뽑지 않는다."""
    if args.study not in optuna.get_all_study_names(storage):
        parser.error(f"study 가 없다: {args.study}")
    source = optuna.load_study(study_name=args.study, storage=storage)
    complete = {
        trial.number: trial
        for trial in source.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    }
    unfinished = [number for number in args.confirm if number not in complete]
    if unfinished:
        parser.error(f"끝난 시도가 아니다: {unfinished}")
    if "seed" not in source.user_attrs:
        parser.error(f"study {args.study} 에 학습 시드 기록이 없다")
    if args.seed == source.user_attrs["seed"]:
        parser.error(f"--seed 는 원래 study 의 시드({args.seed})와 달라야 한다")
    fingerprint, score = _panel_scorer(parser, args)
    shared = {
        "budget": args.budget,
        "panel": fingerprint,
        "method": args.method,
        "training_methods": training_methods(args.game, args.method),
    }
    if args.policy_head:
        shared["policy_head"] = args.policy_head
    _keep_the_same(parser, source, shared)
    study = optuna.create_study(
        study_name=confirm_study_name(args.study),
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.NopPruner(),
    )
    _keep_the_same(parser, study, {**shared, "seed": args.seed})
    done = {
        trial.user_attrs["source"]
        for trial in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    }
    repeated = sorted(n for n in set(args.confirm) if n in done or args.confirm.count(n) > 1)
    if repeated:
        parser.error(f"재확인은 시도마다 한 번이다: {repeated}")
    # 멈춘 작업자가 넣어 둔 시도가 있으면 다시 넣지 않고 그것을 돌린다.
    waiting = {
        trial.user_attrs["source"]
        for trial in study.get_trials(states=(optuna.trial.TrialState.WAITING,))
    }
    for number in args.confirm:
        if number not in waiting:
            study.enqueue_trial(
                complete[number].params, user_attrs={"source": number, "seed": args.seed}
            )
    torch.set_num_threads(1)
    study.optimize(_mini_objective(args, score), n_trials=len(args.confirm), catch=MINI_CAUGHT)
    print(confirmation_report(source, study))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
