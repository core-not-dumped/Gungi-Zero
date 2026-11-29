# 01: Gumbel 탐색 방식

**What to build:** 자가 대국과 평가 대국에서 탐색 방식(PUCT, Gumbel)을 설정으로 고른다. 기본인 PUCT 는 지금과 같은 수를 같은 속도로 둔다. Gumbel 은 mctx 의 `gumbel_muzero_policy` 와 같은 계산을 한다(c_scale 0.1). 자가 대국에서는 노이즈와 temperature 없이 두고 개선된 정책을 정책 타깃으로 남기며, 평가에서는 노이즈를 끈 결정적인 AI 로 둔다. 끝나면 Gumbel 로 틱택토를 처음부터 학습해 완벽한 상대에게 지지 않는다.

**Blocked by:** 없음 (바로 시작할 수 있다)

**결정:** ADR-0009, spec "Implementation Decisions / 탐색 방식·틱택토 검증"

**Status:** ready-for-agent

- [ ] 설정에서 탐색 방식을 고른다. 기본 PUCT 의 자가 대국·학습·채점 결과가 바뀌지 않는다(기존 테스트, `nano-long` 660세대 재채점이 같다)
- [ ] Gumbel 설정에 루트 노이즈나 temperature 수가 섞이면 만들 때 `ValueError`. Gumbel 고유 값(후보 16, c_visit 50, c_scale 0.1, Gumbel 배율 1)은 하이퍼파라미터 한 곳에 있다
- [ ] 탐색 이음새: 탐색 횟수 합 = n(합법수 < m, 합법수 = 1, n < m 포함), Sequential Halving 방문 일정이 mctx 와 같다, 작은 예에서 개선된 정책이 손 계산과 같다, 정책 타깃이 정규형이다(후수 차례), 같은 시드는 같은 결과, 노이즈를 끄면 시드와 무관하다, 탐색이 충분하면 이기는 수를 둔다
- [ ] 자가 대국 이음새: Gumbel 자가 대국이 묶음 크기·작업자 수 1·2 와 상관없이 같은 대국과 학습 샘플을 낸다
- [ ] 채점과 대국 화면의 AI 가 탐색 방식을 받는다(기본 PUCT)
- [ ] 틱택토 검증: Gumbel, 탐색 50 으로 처음부터 학습해 완벽한 상대와 선수·후수 각 100판 무패. `-m from_scratch` 에 넣고 CI 에는 1세대 스모크. 못 통과하면 기준을 낮추지 않고 원인을 찾는다
- [ ] 측정 명령으로 Gumbel 의 나노·미니 세대 시간을 재 PUCT 와 같은 탐색 횟수에서 비교하고 `docs/speedup.md` 에 적는다
- [ ] `-m from_scratch` 를 다시 돌린다. CLAUDE.md 에 틱택토 결과와 탐색 방식 설정을 적는다

spec: "탐색 방식" 1~8, "검증" 9~10.
