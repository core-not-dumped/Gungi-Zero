"""학습의 합성 루트. 게임·하이퍼파라미터·로거를 골라 세대 루프에 넣는다.

uv run python -m scripts.train --game tictactoe --generations 1
uv run python -m scripts.train --game mini-gungi --generations 500 --device cuda --wandb online
uv run python -m scripts.train --game mini-gungi --method gumbel --generations 50 --device cuda
uv run python -m scripts.train --game mini-gungi --generations 800 --device cuda --wandb online \
    --checkpoint-dir <폴더> --resume

`--method gumbel` 은 자가 대국을 Gumbel 로 바꾼다(`scripts.shared.setups.with_method`). 미니 군의는
시작 판도 함께 섞는다(ADR-0010).

`--wandb` 가 `disabled`(기본)면 메모리 로거이고, 끝나면 설정 한 줄과 세대마다 한 줄을 JSON 으로
찍는다. 그 밖에는 세대마다 걸린 초와 함께 바로 찍고 wandb 에도 적는다.

`--resume` 은 끊긴 학습을 `--checkpoint-dir` 의 마지막 저장 세대부터 `--generations` 세대까지
잇는다. 세대 번호와 wandb step 이 이어지고(같은 run 을 이어 쓰고, 안 되면 새 run 에 같은 step
부터), 설정이 다르면 멈춘다. 리플레이 버퍼는 저장하지 않아 이어 한 학습은 끊기지 않은 학습과
가중치가 다를 수 있다 (ADR-0010).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ai.logger import Logger, MemoryLogger
from ai.training import ResumeError
from scripts.shared.loggers import (
    PrintingLogger,
    TeeLogger,
    TimingLogger,
    WandbLogger,
    start_training_wandb,
)
from scripts.shared.setups import SEARCH_METHODS, SETUPS, with_method
from scripts.shared.training import (
    CHECKPOINT_ROOT,
    RESUME_HELP,
    new_checkpoint_dir,
    print_records,
    run,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="자가 대국으로 학습한다")
    parser.add_argument("--game", choices=tuple(SETUPS), default="tictactoe")
    parser.add_argument("--generations", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu 또는 cuda. 재현은 cpu 에서만 보장한다")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=f"기본은 {CHECKPOINT_ROOT}/ 아래에 학습마다 새로 만든다",
    )
    parser.add_argument(
        "--method", choices=SEARCH_METHODS, default=SEARCH_METHODS[0], help="자가 대국 탐색 방식"
    )
    parser.add_argument("--resume", action="store_true", help=RESUME_HELP)
    parser.add_argument("--wandb", choices=("online", "offline", "disabled"), default="disabled")
    args = parser.parse_args(argv)
    if args.generations < 1:
        parser.error("--generations 는 1 이상이다")
    if args.resume and args.checkpoint_dir is None:
        parser.error("--resume 은 이을 --checkpoint-dir 이 있어야 한다")

    directory = args.checkpoint_dir or new_checkpoint_dir(args.game, args.seed)
    wandb_run = None
    memory = MemoryLogger()
    logger: Logger = memory
    try:
        if args.wandb != "disabled":
            resume_from = directory if args.resume else None
            wandb_run = start_training_wandb(args.wandb, "train", resume_from=resume_from)
            # 세대마다 걸린 초(`time/generation_seconds`)도 적는다.
            logger = TimingLogger(TeeLogger(PrintingLogger(), WandbLogger(wandb_run)))
        run(
            with_method(SETUPS[args.game], args.method),
            logger=logger,
            generations=args.generations,
            checkpoint_dir=directory,
            seed=args.seed,
            device=args.device,
            resume=args.resume,
            logger_run_id=None if wandb_run is None else wandb_run.id,
        )
    except (FileExistsError, ResumeError) as error:
        parser.error(str(error))
    finally:
        if wandb_run is not None:
            wandb_run.finish()
    if wandb_run is None:
        print_records(memory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
