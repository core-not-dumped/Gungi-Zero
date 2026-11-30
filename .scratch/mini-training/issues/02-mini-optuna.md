# 02: 미니 Optuna

**What to build:** `scripts.optimize --game mini-gungi` 로 미니의 하이퍼파라미터를 찾는다. 점수는 연습 시작 판에서 상대 패널(랜덤 AI, 탐색 AI 깊이 1·2·3, 01 의 짧은 학습 세대)을 상대로 한 승점의 합이다. 터미널 4개에서 이틀 돌리고, 상위 설정을 다른 시드로 확인해 하나를 고른다.

**Blocked by:** 01

**결정:** ADR-0010 "상대 패널", "Optuna"

**Status:** ready-for-agent — 코드와 상대 패널이 준비됐다(티켓 01). 이틀 실행은 새 세션에서 한다 (2026-11-30)

- [x] `scripts.optimize` 에 `--game`. 게임마다 채점·범위·journal(`optuna/mini.journal`)·계산량 기본값이 다르다. 나노 경로는 결과가 바뀌지 않는다(`tests/test_optimize.py`)
- [x] 미니 범위: lr, 세대당 학습 스텝, 학습 탐색 횟수, 신경망(4×64, 6×64, 6×96). PUCT 면 c_puct·ε. 범위의 근거를 도움말이나 `docs/hyperparameter-search.md` 에 적는다
- [x] 상대 패널을 study 속성에 기록한다(가치표 해시, 다섯 번째 상대의 경로·해시, 시작 판 지문). 다르면 멈춘다
- [x] 중간 점수(25·50·75%)와 마지막 점수. 01 의 깊이 3 시간에 따라 중간 점수의 패널을 줄일지 정하고 적는다
- [x] 스모크 테스트: 탐색 2, 1세대, 시작 판 몇 개, 줄인 패널로 시도 하나가 돌고 점수가 기록된다
- [ ] 이틀 실행(터미널 4개 × 작업자 4개). 다른 학습과 함께 돌리지 않는다
- [ ] 상위 3개 설정을 다른 시드로 다시 돌려 확인하고 하나를 고른다. 시험 시작 판으로 고르지 않는다
- [ ] 고른 값을 `MINI_GUNGI_*` 에 넣고 바꾼 기록을 남긴다. CLAUDE.md 에 명령을 적는다

spec: "Optuna" 18~21.

## Comments

2026-11-30 (에이전트). 코드를 만들었고 이틀 실행은 시작하지 않았다(그때 티켓 02, 지금 01 의 멈춤).

- `scripts.optimize --game mini-gungi`: study `mini-optuna`, journal `optuna/mini.journal`, 방식
  `--method`(기본 gumbel). 나노 경로는 그대로다(`tests/test_optimize.py` 의 기존 테스트 통과).
- 범위(근거는 `suggest_mini` 의 설명): lr 1e-4~3e-3(log), 스텝 50~400(log), 탐색 50~200(25 간격),
  신경망 4×64·6×64·6×96. PUCT 면 c_puct 1.0~3.0, ε 0.15~0.35. 첫 시도는 옮겨 온 값이다.
- 채점은 `scripts/shared/panel.py`. 신경망 쪽을 묶어 둔다(`eval/opening_match.py`, 한 판씩 둔 것과 같은
  대국임을 테스트한다). 한 판씩 두는 `scripts.grade` 로는 패널 한 번에 19분이 걸렸다.
- 중간 점수는 랜덤 AI·탐색 AI 깊이 1·2·3 만으로 매긴다(최대 400). 줄인 이유는 깊이 3 이 아니라
  (수당 15ms) 다섯 번째 상대가 신경망이라 한 판씩 두기 때문이다. 마지막 점수는 끝 체크포인트 셋에서
  패널 전체(최대 500)의 평균이다.
- study 속성에 패널 지문(가치표, 탐색 깊이, 다섯 번째 상대 sha256·방식, 연습 시작 판 지문)과 방식을
  남기고 다르면 멈춘다.

2026-11-30 (에이전트, 뒤). 이틀 실행 전에 재확인 명령을 만들었다(`--confirm`, 실행 중에는 코드를 고치지
않으려고). 선택 규칙(상위 3개를 시드 1 로 다시, 두 시드 평균이 가장 높은 것)은 결과를 보기 전에
ADR-0010 에 적었다. 시도가 끝나면(실패 포함) `resume.pt` 도 지운다.

같은 날 11:22~11:37 에 작업자 셋이 잠깐 돌다 멈췄다. `optuna/mini.journal` 에는 실패 1개(옮겨 온 값,
25% 에서 280)와 "실행 중" 으로 남은 2개뿐이고, `seed` 기록이 없다. 이 journal 로 이어 하면 옮겨 온
값이 다시 돌지 않으므로, 이틀 실행은 새 journal 로 시작한다.

2026-11-30 17:14~17:15 (에이전트, 소유자 승인). 새 journal 로 이틀 실행을 시작했다. 커밋 9821edb 의 코드,
작업자 창 4개(`optuna/mini-worker-<1~4>.cmd`, 기록 `optuna/mini-worker-<번호>.log`), `--trials 1000` 이라
스스로 끝나지 않는다. 2026-12-02 17:15 뒤에 창 네 개를 닫아 멈춘다. 중간에 다시 띄울 때는 같은 `.cmd` 를
연다(그때 "실행 중" 으로 남는 시도가 생긴다). 옛 journal 은 `optuna/mini.journal.aborted-20261130` 이다.
17:19 에 넷 모두 학습 중이었고 GPU 메모리는 4.4/8.2GB 였다.

남은 순서: 멈춘 뒤 `--game mini-gungi --report` → 상위 3개를 창마다 하나씩
`--game mini-gungi --confirm <번호> --seed 1` → 평균이 가장 높은 설정을 `MINI_GUNGI_*` 에 넣는다.

2026-11-30 17:23 (에이전트, 소유자 요청). 작업자 창 4개를 숨겼다(다시 띄우지 않았다). 닫을 창이 보이지
않으므로 멈출 때는 PowerShell 에서 다음을 실행한다.
`Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object CommandLine -match 'mini-worker' | ForEach-Object { taskkill /T /F /PID $_.ProcessId }`

2026-11-30 17:36 (에이전트, 소유자 요청). 위의 실행을 끝난 시도 없이 멈췄다. 탐색 값을 8개로 넓혔다(판 수,
버퍼, 초기 국면 시작 비율, c_scale 추가, 탐색 32~200). 범위와 근거는 ADR-0010 의 "Optuna". 옛 journal 과
기록은 `optuna/mini.journal.4values-20261130`, `mini-worker-<번호>.4values.log` 다. 버퍼가 큰 시도가 메모리를
넘기면 그 시도만 실패한다.
\n2026-11-30 18:00 무렵 (에이전트). 8개 값의 첫 실행(17:50, 커밋 ca9cb8e, 터미널 4 × 작업자 4)은 몇 분 만에\n커밋 메모리가 65.5/66.4GB 가 돼 멈췄다. 끝난 시도는 없다(`optuna/mini.journal.4workers-20261130`). 터미널\n3개 × 자가 대국 작업자 2개로 다시 시작한다. 멈추는 명령은 위와 같고, 이틀의 끝은 새 시작 시각부터 센다.\n