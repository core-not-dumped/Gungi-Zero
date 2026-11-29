# 02: 이어 학습

**What to build:** 끊긴 학습을 같은 명령에 이어 하기 옵션을 붙여 마지막 저장 세대부터 잇는다. 세대 번호와 wandb step 이 이어지고, 설정이 다르면 멈춘다. 체크포인트 파일 형식은 그대로다.

**Blocked by:** 없음 (바로 시작할 수 있다)

**결정:** ADR-0010 Consequences, spec "Implementation Decisions / 이어 학습"

**Status:** ready-for-agent

- [ ] 체크포인트를 저장할 때 같은 폴더에 `resume.pt`(세대 번호, optimizer 상태, 학습 루프 난수 상태, 설정 해시, wandb run id)를 덮어쓴다. `generation-NNNN.pt` 형식은 그대로다
- [ ] `scripts.train` 과 학습 경로(`scripts/shared/training.py`)를 쓰는 명령에 이어 하기 옵션. 이어 할 때만 "체크포인트가 있으면 멈춤"을 건너뛰고, 설정 해시가 다르면 멈춘다
- [ ] 버퍼는 저장하지 않는다. 이어 한 실행은 끊기지 않은 실행과 가중치가 다를 수 있다는 것을 명령 도움말에 적는다
- [ ] wandb 는 같은 run 을 이어 쓴다. 안 되면 새 run 에 같은 step 부터 적는다
- [ ] 테스트: 4세대 학습과 2세대 + 이어 2세대가 같은 세대 번호의 체크포인트를 남긴다, 설정이 다르면 멈춘다, 기존 체크포인트 읽기 테스트가 통과한다
- [ ] 틱택토·나노의 기존 학습 결과가 바뀌지 않는다(기존 테스트). `ai/` 를 건드리므로 `-m from_scratch` 를 다시 돌린다
- [ ] CLAUDE.md 에 이어 하기 옵션을 적는다

spec: "이어 학습" 8~11.
