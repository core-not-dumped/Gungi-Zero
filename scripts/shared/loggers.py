"""합성 루트가 주입하는 로거 (`ai.logger.Logger`)."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from ai.logger import Logger

WANDB_PROJECT = "gungi-zero"


class WandbLogger:
    """wandb 의 run 에 남긴다. run 은 부르는 쪽이 만들고 끝낸다."""

    def __init__(self, run: Any) -> None:
        self._run = run

    def config(self, values: Mapping[str, Any]) -> None:
        self._run.config.update(dict(values))

    def log(self, metrics: Mapping[str, float], step: int) -> None:
        self._run.log(dict(metrics), step=step)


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
