# 01: Gumbel 탐색과 탐색 방식 설정

**What to build:** `ai/` 에 Gumbel 탐색 방식을 더한다. mctx 의 `gumbel_muzero_policy` 와 같은 계산(루트 Gumbel-Top-k + Sequential Halving, 결정적 내부 선택, completed Q·정규화, 개선된 정책)을 하고, 지금의 `MCTS` 와 같은 `search_steps` 모양이라 묶음 평가·답 기억·CUDA graph·작업자를 그대로 쓴다. 자가 대국과 평가 대국에서 탐색 방식을 설정으로 고른다. 기본은 PUCT 이고 지금의 결과는 바뀌지 않는다.

**Blocked by:** 없음

**결정:** ADR-0009, spec "Implementation Decisions / 탐색 방식"

**Status:** ready-for-agent

- [ ] Gumbel 탐색 모듈: 탐색 횟수 합 = n, 후보 수 m = min(16, 합법수), Sequential Halving 일정은 mctx 와 같다
- [ ] completed Q(mixed value 로 채움), 노드 전체 min-max 정규화, σ = (50 + 최대 방문 수) × 0.1 × Q, 내부 선택 `argmax(softmax(logits + σ) − N/(1 + ΣN))`
- [ ] `SearchResult.policy` 를 정책 타깃으로 읽는다(PUCT 는 방문 분포, Gumbel 은 개선된 정책). Gumbel 이 정한 둘 수를 결과에 담는다
- [ ] 자가 대국: Gumbel 일 때 노이즈·temperature 없이 탐색이 정한 수를 둔다
- [ ] 평가: 노이즈를 끈 결정적인 Gumbel AI. `scripts/shared/grading.py`·`players.py` 가 탐색 방식을 받는다
- [ ] 설정: `SelfPlayConfig` 에서 탐색 방식을 고른다. Gumbel 에 노이즈나 temperature 수가 섞이면 `ValueError`. Gumbel 고유 값은 `scripts/shared/hyperparameters.py` 한 곳에. 덮어쓰기(`overrides.py`)에 탐색 방식을 더한다
- [ ] 테스트: spec "Testing Decisions" 의 Gumbel 탐색·설정·자가 대국 이음새 항목
- [ ] `-m from_scratch` 를 다시 돌린다(`ai/` 를 바꿨다)

spec: "탐색 방식" 1~8.
