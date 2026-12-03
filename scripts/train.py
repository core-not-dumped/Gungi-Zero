"""학습의 합성 루트. 게임·하이퍼파라미터·로거를 골라 세대 루프에 넣는다.

uv run python -m scripts.train --game tictactoe --generations 1
uv run python -m scripts.train --game mini-gungi --generations 500 --device cuda --wandb online
uv run python -m scripts.train --game mini-gungi --method gumbel --generations 50 --device cuda
uv run python -m scripts.train --game mini-gungi --generations 800 --device cuda --wandb online \
    --checkpoint-dir <폴더> --resume

`--method gumbel` 은 자가 대국을 Gumbel 로 바꾼다(`scripts.shared.setups.with_method`). 미니 군의는
시작 판도 함께 섞는다(ADR-0010).

하이퍼파라미터는 `scripts.shared.overrides` 의 이름을 옵션으로 덮어쓴다(밑줄은 `-`). 탐색 방식을
바꾼 설정 위에 덮어쓴다. `--c-scale` 은 자가 대국의 Gumbel 에만 쓰고 평가 대국
(`EVALUATION_GUMBEL`)은 그대로다. `--self-play-workers` 는 자가 대국 작업자 수다.
`--self-play-engine rust` 는 자가 대국을 Rust 로 둔다(군의의 Gumbel 만, ADR-0012). 두는 수는 같다.
먼저 `uv run python -m scripts.build_rust` 로 빌드한다.

uv run python -m scripts.train --game mini-gungi --method gumbel --blocks 4 --channels 64 \
    --learning-rate 0.0025 --steps-per-generation 250 --simulations 40 --buffer-generations 40 \
    --episodes-per-generation 250 --c-scale 0.25 --initial-start-fraction 0.36 \
    --self-play-workers 2 --generations 100000 --device cuda --wandb online

6단계의 학습 방법도 옵션으로 켠다. 주지 않으면 꺼져 있다 (`.scratch/training-methods`).

uv run python -m scripts.train --game mini-gungi --method gumbel --generations 2 --device cuda \
    --soft-policy-weight 8 --opponent-policy-weight 0.15 \
    --short-value-weight 0.6 --short-value-horizons 3,10 --value-mix 0.25 \
    --surprise-fraction 0.5 --learning-rate-decay-generations 500 \
    --learning-rate-final-fraction 0.1 --weight-average-decay 0.999 --blocks 6 --channels 96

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
from dataclasses import replace
from pathlib import Path

from ai.logger import Logger, MemoryLogger
from ai.training import SELF_PLAY_ENGINES, ResumeError
from native.rules import RustModuleMissing
from scripts.shared.engines import self_player
from scripts.shared.loggers import (
    PrintingLogger,
    TeeLogger,
    TimingLogger,
    WandbLogger,
    start_training_wandb,
)
from scripts.shared.overrides import OVERRIDABLE, apply_overrides
from scripts.shared.setups import SEARCH_METHODS, SETUPS, GameSetup, with_method
from scripts.shared.training import (
    CHECKPOINT_ROOT,
    RESUME_HELP,
    new_checkpoint_dir,
    print_records,
    run,
)

# 옵션으로 덮어쓰는 이름. 탐색 방식은 `--method` 가 따로 고른다.
_OVERRIDE_OPTIONS = tuple(name for name in OVERRIDABLE if name != "method")


def chosen_setup(args: argparse.Namespace) -> GameSetup:
    """게임 설정에 탐색 방식과 덮어쓴 값을 넣는다. 맞지 않는 값은 `ValueError` 다."""
    setup = with_method(SETUPS[args.game], args.method)
    overrides = {
        name: getattr(args, name) for name in _OVERRIDE_OPTIONS if getattr(args, name) is not None
    }
    if overrides:
        setup = apply_overrides(setup, overrides)
    if args.self_play_workers is not None:
        training = replace(setup.training, self_play_workers=args.self_play_workers)
        setup = replace(setup, training=training)
    if args.self_play_engine is not None:
        training = replace(setup.training, self_play_engine=args.self_play_engine)
        setup = replace(setup, training=training)
    return setup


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
    parser.add_argument("--wandb-name", help="wandb run 이름. 없으면 wandb 가 짓는다")
    parser.add_argument("--self-play-workers", type=int, help="자가 대국 작업자 프로세스 수")
    parser.add_argument(
        "--self-play-engine",
        choices=SELF_PLAY_ENGINES,
        help=f"자가 대국을 두는 쪽. 기본은 {SELF_PLAY_ENGINES[0]}",
    )
    for name in _OVERRIDE_OPTIONS:
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=OVERRIDABLE[name], help="이 값을 덮어쓴다"
        )
    args = parser.parse_args(argv)
    if args.generations < 1:
        parser.error("--generations 는 1 이상이다")
    if args.resume and args.checkpoint_dir is None:
        parser.error("--resume 은 이을 --checkpoint-dir 이 있어야 한다")
    try:
        setup = chosen_setup(args)
        self_player(setup.game, setup.training)
    except (ValueError, RustModuleMissing) as error:
        parser.error(str(error))

    directory = args.checkpoint_dir or new_checkpoint_dir(args.game, args.seed)
    wandb_run = None
    memory = MemoryLogger()
    logger: Logger = memory
    try:
        if args.wandb != "disabled":
            resume_from = directory if args.resume else None
            wandb_run = start_training_wandb(args.wandb, "train", resume_from=resume_from)
            if args.wandb_name is not None:
                wandb_run.name = args.wandb_name
            # 세대마다 걸린 초(`time/generation_seconds`)도 적는다.
            logger = TimingLogger(TeeLogger(PrintingLogger(), WandbLogger(wandb_run)))
        run(
            setup,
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
