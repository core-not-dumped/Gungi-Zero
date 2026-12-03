"""Rust 자가 대국 모듈 `gungi_rust` 를 빌드해 지금의 파이썬 환경에 넣는다 (ADR-0012).

uv run python -m scripts.build_rust [--offline]

Windows 와 리눅스(CI)에서 같은 명령이다. Rust(`rust-toolchain.toml` 의 버전)와 maturin 이 있어야
한다.
`--offline` 은 crate 를 새로 내려받지 않는다. `uv sync` 는 이 모듈을 지우므로 다시 빌드한다
(`uv run` 은 지우지 않는다).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "rust" / "Cargo.toml"
TOOLCHAIN = ROOT / "rust-toolchain.toml"


def build_environment() -> dict[str, str]:
    """빌드에 쓸 환경 변수. 설치한 stable 이 정한 버전과 같으면 그것을 써서 새로 내려받지 않는다."""
    environment = dict(os.environ, VIRTUAL_ENV=sys.prefix)
    cargo = Path.home() / ".cargo" / "bin"
    if cargo.is_dir():
        environment["PATH"] = f"{cargo}{os.pathsep}{environment.get('PATH', '')}"
    if "RUSTUP_TOOLCHAIN" not in environment and _stable_is_the_pinned_version(environment):
        environment["RUSTUP_TOOLCHAIN"] = "stable"
    return environment


def pinned_version() -> str:
    found = re.search(r'^channel = "([0-9.]+)"', TOOLCHAIN.read_text(encoding="utf-8"), re.M)
    assert found is not None, "rust-toolchain.toml 에 버전이 있다"
    return found[1]


def _stable_is_the_pinned_version(environment: dict[str, str]) -> bool:
    rustup = shutil.which("rustup", path=environment["PATH"])
    if rustup is None:
        return False
    # `rustup run` 은 없는 도구를 내려받지 않고 실패한다.
    asked = subprocess.run(
        [rustup, "run", "stable", "rustc", "--version"],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    return asked.stdout.startswith(f"rustc {pinned_version()} ")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Rust 자가 대국 모듈을 빌드한다")
    parser.add_argument("--offline", action="store_true", help="crate 를 새로 내려받지 않는다")
    args = parser.parse_args(argv)

    environment = build_environment()
    maturin = shutil.which("maturin", path=environment["PATH"])
    if maturin is None:
        parser.error("maturin 이 없다. 먼저 설치한다: uv tool install maturin==1.16.0")
    command = [maturin, "develop", "--release", "--locked", "--uv"]
    command += ["--manifest-path", str(MANIFEST)]
    if args.offline:
        command.append("--offline")
        environment["UV_OFFLINE"] = "1"
    return subprocess.run(command, cwd=ROOT, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
