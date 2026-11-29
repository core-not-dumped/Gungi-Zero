# 02: Gumbel 틱택토 검증

**What to build:** Gumbel 로 틱택토를 처음부터 학습해, 탐색 50(지금의 PUCT 검증과 같다)에서 완벽한 상대와 선수·후수 각 100판을 지지 않는지 확인한다. `-m from_scratch` 에 넣고, CI 에는 1세대 스모크만 둔다.

**Blocked by:** 01

**결정:** ADR-0009 "구현이 맞는지 먼저 확인한다", spec "Implementation Decisions / 틱택토 검증"

**Status:** ready-for-agent

- [ ] `scripts.verify_tictactoe` 가 탐색 방식을 고른다. 시드·판정 기준·탐색 횟수는 PUCT 와 같다
- [ ] 틱택토의 Gumbel 설정(PUCT 고유 값만 바꾼다)을 하이퍼파라미터 파일에 둔다
- [ ] `-m from_scratch` 테스트와 CI 스모크
- [ ] 통과하지 못하면 기준을 낮추지 않는다. 원인을 찾고, 하이퍼파라미터를 바꿨다면 바꾼 기록을 남긴다
- [ ] 결과(통과 여부, 가치 일치율, 서로 다른 대국 수, 시간)를 CLAUDE.md 의 틱택토 절과 보고서에 적는다

spec: "검증" 9~10.
