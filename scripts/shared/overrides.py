"""학습 설정의 값을 이름으로 덮어쓴다. 튜닝 실험과 탐색 방식 비교가 설정 파일을 고치지 않고 값을
바꾼다."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, replace
from typing import Any

from ai.resnet import ResNetConfig
from ai.self_play import SelfPlayConfig
from ai.training import TrainingConfig
from scripts.shared.setups import GameSetup, with_method

_INTEGERS = (
    "episodes_per_generation",
    "buffer_generations",
    "steps_per_generation",
    "batch_size",
    "simulations",
    "exploration_moves",
    "parallel_games",
    "evaluation_cache",
    "checkpoint_every",
    "blocks",
    "channels",
    "learning_rate_decay_generations",
    # 6단계의 자가 대국 방법 (`SelfPlayConfig`, 보관함은 `TrainingConfig`).
    "simulations_generations",
    "simulations_start",
    "simulations_end",
    "gumbel_exploration_moves",
    "full_simulations",
    "fast_simulations",
    "regret_buffer_size",
)
_REALS = (
    "learning_rate",
    "weight_decay",
    "c_puct",
    "dirichlet_alpha",
    "dirichlet_epsilon",
    "initial_start_fraction",
    # Gumbel 자가 대국의 Q 배율. 평가(`EVALUATION_GUMBEL`)는 바꾸지 않는다.
    "c_scale",
    # 6단계의 학습 방법. 끄고 켜는 값은 `TrainingConfig` 와 `SelfPlayConfig` 에 적혀 있다.
    "soft_policy_weight",
    "opponent_policy_weight",
    "short_value_weight",
    "value_mix",
    "surprise_fraction",
    "learning_rate_final_fraction",
    "weight_average_decay",
    "full_search_fraction",
    "regret_start_fraction",
    "regret_temperature",
    "regret_update",
)


def _horizons(text: str) -> tuple[float, ...]:
    """`3,10` → `(3.0, 10.0)`."""
    return tuple(float(part) for part in text.split(","))


# 덮어쓸 수 있는 이름 → 명령의 글자를 값으로 바꾸는 법.
OVERRIDABLE: dict[str, Callable[[str], Any]] = {
    **{name: int for name in _INTEGERS},
    **{name: float for name in _REALS},
    "short_value_horizons": _horizons,
    # 자가 대국의 탐색 방식 (`scripts.shared.setups.with_method`). 다른 값보다 먼저 바꾼다.
    "method": str,
}
# 덮어쓰는 이름과 설정의 필드 이름이 다른 것.
_NOISE = {"dirichlet_alpha": "alpha", "dirichlet_epsilon": "epsilon"}


def apply_overrides(setup: GameSetup, overrides: Mapping[str, Any]) -> GameSetup:
    """`setup` 에서 `overrides` 의 값만 바꾼 설정. 모르는 이름이나 탐색 방식은 `ValueError` 다.

    `method` 는 탐색 방식만 바꾸고(`with_method`), 나머지 값은 바꾼 설정 위에 덮어쓴다. Gumbel 에
    루트 노이즈나 temperature 수를 주면, PUCT 에 `c_scale` 이나 Gumbel 에만 쓰는 학습 방법을 주면
    `ValueError` 다.
    """
    unknown = sorted(set(overrides) - set(OVERRIDABLE))
    if unknown:
        raise ValueError(f"덮어쓸 수 없는 이름이다: {unknown}")
    if "method" in overrides:
        setup = with_method(setup, overrides["method"])

    def chosen(config: type) -> dict[str, Any]:
        names = {field.name for field in fields(config)}
        return {name: value for name, value in overrides.items() if name in names}

    noise = setup.training.self_play.root_noise
    noise_overrides = {_NOISE[name]: value for name, value in overrides.items() if name in _NOISE}
    if noise_overrides:
        if noise is None:
            raise ValueError(f"루트 노이즈가 없는 탐색 방식이다: {sorted(noise_overrides)}")
        noise = replace(noise, **noise_overrides)
    gumbel = setup.training.self_play.gumbel
    if "c_scale" in overrides:
        if gumbel is None:
            raise ValueError("c_scale 은 Gumbel 탐색의 값이다")
        gumbel = replace(gumbel, c_scale=overrides["c_scale"])
    self_play = replace(
        setup.training.self_play, root_noise=noise, gumbel=gumbel, **chosen(SelfPlayConfig)
    )
    training = replace(setup.training, self_play=self_play, **chosen(TrainingConfig))
    return replace(
        setup,
        training=training,
        network=replace(setup.network, **chosen(ResNetConfig)),
        initial_start_fraction=overrides.get(
            "initial_start_fraction", setup.initial_start_fraction
        ),
    )
