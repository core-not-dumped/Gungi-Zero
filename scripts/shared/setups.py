"""학습하고 재는 게임마다의 설정. 명령은 게임 이름으로 여기서 설정을 고른다."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from ai.resnet import ResNetConfig
from ai.self_play import SelfPlayConfig
from ai.training import TrainingConfig
from games.base import Game
from games.middle_gungi import MIDDLE_GUNGI
from games.mini_gungi import BASIC_KINDS, MINI_GUNGI, Gungi, VariantConfig
from games.nano_gungi import NANO_GUNGI
from games.tictactoe import SIZE, TicTacToe
from scripts.shared.hyperparameters import (
    GUMBEL,
    GUMBEL_SURPRISE_FRACTION,
    MIDDLE_GUNGI_EVALUATION_SIMULATIONS,
    MIDDLE_GUNGI_GUMBEL_C_SCALE,
    MIDDLE_GUNGI_GUMBEL_INITIAL_START_FRACTION,
    MIDDLE_GUNGI_GUMBEL_START_PLIES,
    MIDDLE_GUNGI_NETWORK,
    MIDDLE_GUNGI_TRAINING,
    MINI_GUNGI_EVALUATION_SIMULATIONS,
    MINI_GUNGI_GUMBEL_C_SCALE,
    MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION,
    MINI_GUNGI_GUMBEL_START_PLIES,
    MINI_GUNGI_NETWORK,
    MINI_GUNGI_TRAINING,
    NANO_GUNGI_EVALUATION_SIMULATIONS,
    NANO_GUNGI_INITIAL_START_FRACTION,
    NANO_GUNGI_NETWORK,
    NANO_GUNGI_TRAINING,
    TICTACTOE_EVALUATION_SIMULATIONS,
    TICTACTOE_NETWORK,
    TICTACTOE_TRAINING,
)


@dataclass(frozen=True)
class GameSetup:
    """학습할 게임 하나와 그 설정."""

    name: str
    game: Game[Any, Any]
    # 변형 설정. 학습 기록에 그대로 남겨 종료 규칙이 다른 학습을 구분한다 (ADR-0004).
    variant: dict[str, Any]
    # 끝난 국면 → 종료 사유 이름.
    end_reason: Callable[[Any], str]
    network: ResNetConfig
    training: TrainingConfig
    # 자가 대국 가운데 초기 국면에서 시작하는 판의 비율. 1 보다 작으면 나머지는 `mixed_starts` 가
    # 고른 국면에서 시작한다.
    initial_start_fraction: float = 1.0
    # 실력을 잴 때의 MCTS 탐색 횟수.
    evaluation_simulations: int = 100
    # 있으면 초기 국면이 아닌 판은 상태를 모두 돌지 않고, 초기 국면에서 이 범위의 수만큼 무작위로
    # 둔 판이다 (`random_walk_starts`). 상태를 다 돌 수 없는 게임(미니 군의)에 쓴다.
    start_walk_plies: tuple[int, int] | None = None


# Gumbel 로 바꿀 때 자가 대국의 시작 판 규칙을 함께 바꾸는 게임: (초기 국면의 비율, 무작위로 두는
# 수의 범위). 틱택토는 `scripts.verify_tictactoe` 가 따로 고른다.
GUMBEL_STARTS: dict[str, tuple[float, tuple[int, int]]] = {
    "mini-gungi": (MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION, MINI_GUNGI_GUMBEL_START_PLIES),
    "middle-gungi": (MIDDLE_GUNGI_GUMBEL_INITIAL_START_FRACTION, MIDDLE_GUNGI_GUMBEL_START_PLIES),
}

# Gumbel 로 바꿀 때 자가 대국의 c_scale 을 `GUMBEL` 과 달리 두는 게임. 평가는 바꾸지 않는다.
GUMBEL_C_SCALES: dict[str, float] = {
    "mini-gungi": MINI_GUNGI_GUMBEL_C_SCALE,
    "middle-gungi": MIDDLE_GUNGI_GUMBEL_C_SCALE,
}

# 탐색 방식의 이름 (`CONTEXT.md`). 첫 번째가 기본이다.
SEARCH_METHODS = ("puct", "gumbel")


def with_method(setup: GameSetup, method: str) -> GameSetup:
    """자가 대국의 탐색 방식만 바꾼 설정. 탐색 횟수와 학습 설정은 그대로다.

    `SETUPS` 의 설정은 모두 PUCT 라 Gumbel 로만 바꾼다. Gumbel 설정을 PUCT 로 돌리면 루트 노이즈와
    temperature 수를 알 수 없어 `ValueError` 다.

    Gumbel 은 PUCT 고유 값(루트 노이즈, temperature 수) 대신 `GUMBEL` 을 쓴다 (ADR-0009). c_scale 은
    게임마다 다를 수 있다(`GUMBEL_C_SCALES`).
    """
    if method not in SEARCH_METHODS:
        raise ValueError(f"모르는 탐색 방식이다: {method!r}")
    self_play = setup.training.self_play
    if method == self_play.method:
        return setup
    if method == "puct":
        raise ValueError("PUCT 의 루트 노이즈와 temperature 수는 하이퍼파라미터에서 고른다")
    c_scale = GUMBEL_C_SCALES.get(setup.name, GUMBEL.c_scale)
    gumbel = SelfPlayConfig(self_play.simulations, gumbel=replace(GUMBEL, c_scale=c_scale))
    training = replace(setup.training, self_play=gumbel)
    # 군의 학습은 M5 도 항상 켠다. M5 는 Gumbel 에서만 켤 수 있어 여기서 켠다.
    if setup.name in GUMBEL_STARTS:
        training = replace(training, surprise_fraction=GUMBEL_SURPRISE_FRACTION)
    setup = replace(setup, training=training)
    # temperature 가 없어 드문 국면을 겪지 못하므로 시작 판을 섞는 게임 (ADR-0010).
    if setup.name in GUMBEL_STARTS:
        fraction, plies = GUMBEL_STARTS[setup.name]
        setup = replace(setup, initial_start_fraction=fraction, start_walk_plies=plies)
    return setup


def gungi_variant(config: VariantConfig) -> dict[str, Any]:
    """판 크기, 말 구성(선수의 배치. 후수는 180° 회전이다), 종료 규칙. 손패와 나노·미니에 없는 말
    목록은 있을 때만 적어, 그 전의 기록과 설정 해시를 바꾸지 않는다."""
    variant: dict[str, Any] = {
        "width": config.width,
        "height": config.height,
        "max_tier": config.max_tier,
        "pieces": [
            {"kind": piece.kind.name, "column": piece.column, "row": piece.row}
            for piece in config.setup
        ],
        "move_limit": config.move_limit,
        "repetition_limit": config.repetition_limit,
    }
    if config.hand:
        variant["hand"] = [kind.name for kind in config.hand]
    if config.kinds != BASIC_KINDS:
        variant["kinds"] = [kind.name for kind in config.kinds]
    return variant


def _gungi(
    name: str,
    config: VariantConfig,
    network: ResNetConfig,
    training: TrainingConfig,
    *,
    evaluation_simulations: int,
    initial_start_fraction: float = 1.0,
) -> GameSetup:
    """군의 변형 하나의 설정. 새 변형은 `Gungi` 가 받는 설정이면 여기에 더하면 된다."""
    game = Gungi(config)

    def end_reason(position: Any) -> str:
        reason = game.end_reason(position)
        assert reason is not None, "끝난 국면에만 묻는다"
        return reason.name

    return GameSetup(
        name,
        game,
        gungi_variant(config),
        end_reason,
        network,
        training,
        initial_start_fraction,
        evaluation_simulations,
    )


def _tictactoe() -> GameSetup:
    game = TicTacToe()

    def end_reason(position: Any) -> str:
        # 비기는 것은 판이 찼을 때뿐이고, 승패는 줄이 정한다.
        outcome = game.outcome(position)
        assert outcome is not None, "끝난 국면에만 묻는다"
        return "BOARD_FULL" if outcome.winner is None else "LINE"

    variant = {
        "width": SIZE,
        "height": SIZE,
        "max_tier": 1,
        # 처음 판은 비어 있고, 수 제한과 반복 규칙이 없다.
        "pieces": [],
        "move_limit": None,
        "repetition_limit": None,
    }
    return GameSetup(
        "tictactoe",
        game,
        variant,
        end_reason,
        TICTACTOE_NETWORK,
        TICTACTOE_TRAINING,
        evaluation_simulations=TICTACTOE_EVALUATION_SIMULATIONS,
    )


SETUPS: dict[str, GameSetup] = {
    setup.name: setup
    for setup in (
        _tictactoe(),
        _gungi(
            "nano-gungi",
            NANO_GUNGI,
            NANO_GUNGI_NETWORK,
            NANO_GUNGI_TRAINING,
            evaluation_simulations=NANO_GUNGI_EVALUATION_SIMULATIONS,
            initial_start_fraction=NANO_GUNGI_INITIAL_START_FRACTION,
        ),
        _gungi(
            "mini-gungi",
            MINI_GUNGI,
            MINI_GUNGI_NETWORK,
            MINI_GUNGI_TRAINING,
            evaluation_simulations=MINI_GUNGI_EVALUATION_SIMULATIONS,
        ),
        _gungi(
            "middle-gungi",
            MIDDLE_GUNGI,
            MIDDLE_GUNGI_NETWORK,
            MIDDLE_GUNGI_TRAINING,
            evaluation_simulations=MIDDLE_GUNGI_EVALUATION_SIMULATIONS,
        ),
    )
}
