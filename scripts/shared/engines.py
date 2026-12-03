"""자가 대국을 두는 쪽을 설정에서 고른다 (ADR-0012)."""

from __future__ import annotations

from ai.self_play import SelfPlayer, play_self_play_episodes
from ai.training import TrainingConfig
from games.base import Game
from native import self_play as rust_self_play


def self_player(game: Game, config: TrainingConfig) -> SelfPlayer:
    """`config.self_play_engine` 이 고른 쪽. Rust 로 둘 수 없으면 만들기 전에 멈춘다 — Rust 모듈이
    없으면 `native.rules.RustModuleMissing`, 군의가 아니거나 Gumbel 이 아니면 `ValueError` 다.
    """
    if config.self_play_engine == "python":
        return play_self_play_episodes
    rust_self_play.check_playable(game, config.self_play)
    return rust_self_play.play_self_play_episodes
