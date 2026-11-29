"""합성 루트의 로거. wandb 의 run 자리에는 가짜를 꽂아 네트워크 없이 본다."""

import json
from pathlib import Path
from typing import Any

import pytest

from ai.checkpoint import ResumeState, save_resume
from ai.logger import MemoryLogger
from scripts.shared.loggers import PrintingLogger, TeeLogger, WandbLogger, start_training_wandb


class FakeConfig(dict):
    def update(self, values: Any, allow_val_change: bool = False) -> None:
        super().update(values)


class FakeRun:
    def __init__(self) -> None:
        self.config = FakeConfig()
        self.logged: list[tuple[dict, int]] = []

    def log(self, metrics: dict, step: int) -> None:
        self.logged.append((metrics, step))


def test_the_wandb_logger_passes_the_config_and_the_steps_to_the_run() -> None:
    run = FakeRun()
    logger = WandbLogger(run)

    logger.config({"game": "nano-gungi", "variant": {"move_limit": 200}})
    logger.config({"evaluation": {"simulations": 100}})
    logger.log({"loss/total": 1.5}, step=3)

    assert run.config == {
        "game": "nano-gungi",
        "variant": {"move_limit": 200},
        "evaluation": {"simulations": 100},
    }
    assert run.logged == [({"loss/total": 1.5}, 3)]


def test_the_printing_logger_writes_a_json_line_for_each_call(
    capsys: pytest.CaptureFixture[str],
) -> None:
    logger = PrintingLogger()

    logger.config({"seed": 0})
    logger.log({"loss/total": 1.5}, step=3)

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines == [{"seed": 0}, {"step": 3, "loss/total": 1.5}]


def test_the_tee_logger_gives_every_logger_the_same_calls() -> None:
    first, second = MemoryLogger(), MemoryLogger()
    logger = TeeLogger(first, second)

    logger.config({"seed": 0})
    logger.log({"loss/total": 1.5}, step=1)

    for each in (first, second):
        assert each.configuration == {"seed": 0}
        assert each.records == [(1, {"loss/total": 1.5})]


class FakeWandb:
    """`wandb.init` 의 자리. 이어 연 run 에는 `next_step` 부터 적을 수 있다."""

    def __init__(self, next_step: int | None) -> None:
        self.next_step = next_step
        self.calls: list[dict] = []
        self.finished: list[str] = []

    def init(self, **options: Any) -> Any:
        self.calls.append(options)
        if "id" in options and self.next_step is None:
            raise RuntimeError("run 이 없다")
        wandb = self

        class Run:
            id = options.get("id", "new")
            step = wandb.next_step if "id" in options else 0

            def finish(self) -> None:
                wandb.finished.append(self.id)

        return Run()


def saved_resume(directory: Path, generation: int, run_id: str | None) -> Path:
    save_resume(directory, ResumeState(generation, {}, (3, (1, 2), None), "hash", run_id))
    return directory


@pytest.mark.parametrize(("next_step", "same_run"), [(6, True), (8, False), (None, False)])
def test_a_resumed_training_reopens_its_run_only_when_the_next_steps_are_free(
    tmp_path: Path, next_step: int | None, same_run: bool
) -> None:
    """마지막 저장 세대가 5 다. wandb 는 이미 지난 step 의 기록을 버린다."""
    wandb = FakeWandb(next_step)

    run = start_training_wandb(
        "online", "train", resume_from=saved_resume(tmp_path, 5, "abc"), wandb=wandb
    )

    assert wandb.calls[0]["id"] == "abc"
    assert run.id == ("abc" if same_run else "new")
    assert wandb.finished == (["abc"] if next_step == 8 else [])


def test_a_training_without_a_run_id_or_offline_opens_a_new_run(tmp_path: Path) -> None:
    wandb = FakeWandb(6)

    start_training_wandb(
        "online", "train", resume_from=saved_resume(tmp_path, 5, None), wandb=wandb
    )
    start_training_wandb(
        "offline", "train", resume_from=saved_resume(tmp_path, 5, "a"), wandb=wandb
    )
    start_training_wandb("online", "train", wandb=wandb)

    assert [call.get("id") for call in wandb.calls] == [None, None, None]
