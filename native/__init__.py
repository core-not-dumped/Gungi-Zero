"""Rust 로 옮긴 군의 자가 대국을 Python 에서 쓰는 얇은 코드 (ADR-0012).

`ai/`·`games/`·`engine/` 을 import 해도 된다. 이 패키지를 import 하는 것은 `scripts/` 와
테스트뿐이고, 컴파일한 모듈 `gungi_rust` 를 import 하는 것은 이 패키지뿐이다.
"""
