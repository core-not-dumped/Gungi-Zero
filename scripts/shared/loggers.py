"""합성 루트가 주입하는 로거 (`ai.logger.Logger`)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from ai.checkpoint import load_resume
from ai.logger import Logger

WANDB_PROJECT = "gungi-zero"


class WandbLogger:
    """wandb 의 run 에 남긴다. run 은 부르는 쪽이 만들고 끝낸다."""

    def __init__(self, run: Any) -> None:
        self._run = run

    def config(self, values: Mapping[str, Any]) -> None:
        # 이어 한 학습은 세대 수나 장치를 바꿔 같은 run 에 다시 적는다.
        self._run.config.update(dict(values), allow_val_change=True)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self._run.log(dict(metrics), step=step)


def start_training_wandb(
    mode: Literal["online", "offline", "disabled"],
    job_type: str,
    *,
    resume_from: Path | None = None,
    wandb: Any = None,
) -> Any:
    """학습의 wandb run 을 연다. `resume_from` 은 이어 할 체크포인트 폴더다.

    그 폴더의 `resume.pt` 에 run id 가 있으면 그 run 을 이어 연다. 마지막 저장 세대 다음 step 부터
    적을 수 있을 때만 그 run 을 쓴다 — wandb 는 이미 지난 step 의 기록을 버린다. 끊기기 전에 저장
    세대보다 뒤의 세대까지 적었거나, 이어 열지 못하면(오프라인, 지워진 run) 새 run 을 열어 같은
    step 부터 적는다. `wandb` 는 테스트가 바꿔 넣는 모듈이다.
    """
    if wandb is None:
        # torch 처럼 무거워 쓸 때 import 한다.
        import wandb
    state = None if resume_from is None else load_resume(resume_from)
    if state is not None and state.logger_run_id and mode == "online":
        try:
            run = wandb.init(
                project=WANDB_PROJECT, job_type=job_type, id=state.logger_run_id, resume="must"
            )
        except Exception as error:  # wandb 는 여러 종류로 실패한다.
            print(f"wandb run {state.logger_run_id} 를 이어 열지 못해 새 run 을 연다: {error}")
        else:
            if run.step <= state.generation + 1:
                return run
            print(f"wandb run {run.id} 에 {run.step - 1} step 까지 적혀 있어 새 run 을 연다")
            run.finish()
    return wandb.init(project=WANDB_PROJECT, job_type=job_type, mode=mode)


class PrintingLogger:
    """받는 대로 JSON 한 줄씩 찍는다. 긴 학습의 진행을 터미널과 로그 파일에서 본다."""

    def config(self, values: Mapping[str, Any]) -> None:
        print(json.dumps(dict(values), ensure_ascii=False), flush=True)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        print(json.dumps({"step": step, **metrics}, ensure_ascii=False), flush=True)


class TeeLogger:
    """받은 것을 여러 로거에 그대로 넘긴다."""

    def __init__(self, *loggers: Logger) -> None:
        self._loggers = loggers

    def config(self, values: Mapping[str, Any]) -> None:
        for logger in self._loggers:
            logger.config(values)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        for logger in self._loggers:
            logger.log(metrics, step)


class TimingLogger:
    """세대 기록마다 앞 기록(처음에는 만든 때)부터 걸린 초를 `time/generation_seconds` 로 더해
    넘기고 `seconds` 에 모은다. 첫 세대에는 작업자 프로세스를 띄우는 시간이 들어간다."""

    def __init__(self, inner: Logger) -> None:
        self._inner = inner
        self.seconds: list[float] = []
        self._last = time.perf_counter()

    def config(self, values: Mapping[str, Any]) -> None:
        self._inner.config(values)

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        now = time.perf_counter()
        self.seconds.append(now - self._last)
        self._last = now
        self._inner.log({**metrics, "time/generation_seconds": self.seconds[-1]}, step)
