# gungi-zero

헌터헌터 군의(Gungi)를 AlphaZero 계열 자가 대국 강화학습으로 학습시키는 프로젝트.
MCTS·자가 대국·학습 루프는 프레임워크 없이 직접 구현한다. 신경망은 PyTorch, 기록은 wandb 다.

코드를 만지기 전에 `CONTEXT.md`(용어)와 건드리는 영역의 `docs/adr/`(되돌리기 어려운 결정)를 읽는다.

## 현재: 5단계 뒤 — 다음은 6단계(학습 최적화)

5단계(미니 군의 학습)는 2026-12-02 에 끝났다. 결과는 `docs/mini-training-report.md` 이고, 가장 강한 세대는 `checkpoints/mini-day/B/generation-1020.pt`(git 제외, 시험 시작 판 기준 Elo 약 1610, 탐색 AI 깊이 3 보다 약 260 높다)다. 뒤이은 티켓 04(미니 난이도 단계와 형세 표시, `.scratch/mini-training/issues/04-mini-levels-in-play-screen.md`)도 2026-12-02 에 끝났다 — 미니 단계는 600·800·1000·1200·1400·1600 이다(`--bases 5 10 25`). 설계는 `.scratch/mini-training/spec.md` 와 ADR-0010 에 있다.

## 2.5단계 — 나노 군의 검증 (완료 기준을 아직 넘지 못함)

2.5단계는 닫지 않고 5단계로 넘어갔다. 지금까지 가장 좋은 결과는 시험 판 PUCT 800 에서 Gumbel 탐색 100, 100세대의 199/200 이다(4단계 비교 실험, `docs/gumbel-comparison-report.md`).

완료 기준: 완벽한 상대와 **풀이에서 뽑은 시험 판 200개에서 이론값**을 지킨다 (`.scratch/alphazero-verification/spec.md`, ADR-0007).

설계하기 전에 읽는다.

- `games/base.py` 의 "프레임"·"잘못된 입력" 절 — 정규형에서 승패 부호와 행동 인덱스가 옮겨지는 법
- `.scratch/mini-gungi-engine/notes-architecture-followups.md` — 2단계 설계에서 정한 것과 미룬 것
- `docs/encode-speed.md` — `canonical` 은 후수 차례에서 경로 길이에 비례해 비싸다

틱택토에는 경로·탑·쌓기가 없다. 반복, 수 진행도, 군의 메커니즘은 2단계 검증을 통과했어도 확인되지 않았다.

### 나노 군의 풀이

- `uv run python -m scripts.solve_nano` — 나노 군의를 풀어 `solutions/` 에 저장한다(git 제외). 룰 엔진이나 solver 를 바꾸면 다시 만든다.
- `uv run python -m scripts.verify_nano --device cuda` — 나노 군의로 학습해 시험 판을 잰다(wandb 기록). 새 배치(2026-11-28)의 최고 결과는 `nano-long` 660세대의 197/200(탐색 800)이고, 결과는 모두 `docs/nano-verification-report.md` 에 있다.
- `uv run python -m scripts.optimize --trials 100` — Optuna 로 하이퍼파라미터를 찾는다. 여러 터미널에서 같은 명령을 띄우면 `optuna/` 의 study 를 나눠 한다. `--report` 는 상위 시도를 찍는다. 시도마다 계산량(`--budget`)을 맞추고 점수는 연습용 판이다. `--game mini-gungi` 는 미니 study(`optuna/mini.journal`)이고, 점수는 연습 시작 판에서 상대 패널(`scripts/shared/panel.py`: 랜덤 AI, 탐색 AI 깊이 1·2·3, 티켓 01 의 짧은 학습 세대)과 둔 승점의 합이다(ADR-0010). 고르는 값은 lr, 학습 스텝, 학습 탐색 횟수, 판 수, 버퍼, 신경망, 초기 국면 시작 비율, 자가 대국의 c_scale 이다(Gumbel, 범위는 ADR-0010). 중간 보고는 신경망이 아닌 네 상대로만 매긴다. study 에 패널 지문을 남겨 패널이 바뀌면 멈춘다. 이틀 실행 뒤에는 `--game mini-gungi --report` 의 상위 3개를 `--game mini-gungi --confirm <번호> --seed 1` 로 다시 돌려(터미널마다 번호 하나) 두 시드의 평균이 가장 높은 설정을 고른다. 실행 중에는 코드를 고치지 않는다 — 자가 대국 작업자가 새로 뜰 때 바뀐 코드를 읽는다. 미니 Optuna 는 터미널 3개 × 자가 대국 작업자 2개(`--self-play-workers` 기본)로 돌린다. 4 × 4 는 32GB 메모리를 채운다.
- `uv run wandb sweep sweeps/nano-wide.yaml` 뒤 `uv run wandb agent <ID>` — 튜닝 실험을 차례로 돌린다(`scripts.tune`). 채점은 시험 판이 아니라 연습용 판이다. 시험 판 점수로 설정을 고르지 않는다.
- `uv run python -m scripts.grade --checkpoint <파일>…` — 저장한 세대를 빠르게 채점한다(나노는 시험 판, 그 밖의 게임은 랜덤 AI·기준 세대와의 대국). `--game mini-gungi` 로 게임을 고른다. 미니와 미들은 `--opening-set test|practice`(기본 test)로 시험 시작 판·연습 시작 판을 고르고(`rate` 도 같다), 하이퍼파라미터는 연습 시작 판으로 고른다 (ADR-0010). 두 묶음의 지문은 고정값이라 룰 엔진을 바꾸면 채점이 멈춘다. 그때는 `scripts/shared/openings.py` 와 ADR-0010 의 지문을 고친다(나노 연습용 판과 같은 관례).
- `uv run python -m scripts.rate --checkpoint-dir <폴더> > <기록>` — 저장한 세대마다 Elo(랜덤 AI 0점)를 매겨 wandb 의 새 run 에 적는다. `--game` 으로 게임을 고른다. 나노의 시작 판은 시험 판이라 풀이가 있어야 하고, 그 밖은 3수(미니·미들은 5수) 안에 승패가 강제되지 않는 판이다. Gumbel 로 학습한 세대는 `--method gumbel` 로 둔다. 신경망이 두므로 `--device cuda`(기본)로 돌린다 — CPU 에서는 신경망끼리의 대진 하나가 몇 시간 걸린다(2026-12-01). 이 대진 안의 상대값이라 완료 기준을 대신하지 않는다.
- `uv run python -m scripts.make_levels --elo-log <기록> --device cuda --workers 9` — 목표 Elo(±20, 맨 위보다 낮게 깎는다)마다의 단계와 맨 위 단계를 `levels/` 에 저장한다(git 제외). 목표는 나노 600·700·800·900, 그 밖은 600 부터 200 간격이고 마지막 목표와 맨 위 사이가 300 보다 크면 하나 더 더한다(소유자 결정, 2026-12-02). 맨 위는 풀이가 있으면 완벽한 상대, 없으면 가장 강한 세대이고 Elo 를 잰 방식(기록의 `method`)으로 둔다. 아래 단계는 가장 강한 세대나 이른 세대(PUCT 탐색 32번)가 1위 수 대신 2·3위 수(방문 비율 10% 이상), 모자라면 2~5위 수(3% 이상)를 두는 확률을 맞춘다. 풀이가 없는 게임은 기록의 점수를 고정하고 후보의 점수만 그 상대들에 맞춘다. 후보는 기록에 탐색 AI(`rate --search-depths`)가 있으면 탐색 AI 들·맨 위와 둔다(랜덤 AI 전승 대진이 함께 맞추면 축을 끌어내린다, 2026-12-02). 탐색 AI 는 단계로 넣지 않는다(소유자 결정). 이른 세대 기반은 Elo 를 재지 않은 저장 세대여도 되고 `--bases <세대…>` 로 고른다(기본은 첫 저장 세대). 단계 파일은 Elo 순이다. 쓰인 가중치는 `levels/<게임>/` 에 복사한다. 미니는 판정 3 의 기록으로 `--elo-log checkpoints/mini-day/search-elo-B.out --bases 5 10 25` 로 만든다(5세대는 가장 세게 두어도 약 890, 1020세대는 가장 약하게 두어도 1196 이라 사이를 10·25세대로 채운다).
- `uv run python -m scripts.play` — pygame 대국 화면. `levels/<게임>.json` 이 있으면 그 판에서 난이도를 Elo 순으로 고른다. 이름은 50 단위로 반올림한 "Elo 850" 이고, 맨 위 단계만 정확한 점수에 "(최고단계)" 를 붙인다(소유자 결정, 2026-12-02). 신경망 상대와 추천수는 `--device`(기본은 CUDA 가 있으면 cuda)에서 둔다. 난이도가 있는 판에서는 가장 강한 신경망 단계가 PUCT 로 1600번까지 탐색하며 20번마다 다듬은 추천수를 "AI 추천수" 스위치를 켜 둔 동안 사람 차례마다 순위 색의 반투명 화살표와 "① 72%" 배지로 보이고(`MCTS.search_progress`, 트리 하나를 키운다. 둔 뒤 상대가 3수 안에 강제로 이기는 수는 빼고, 모두 그런 수면 바로 다음 수에 지는 수만 뺀다. 모든 수가 바로 다음 수에 지면 화살표 대신 "어떤 수를 두어도 집니다" 를 보인다 — `scripts.shared.levels.without_forced_losses`), 양쪽 차례 모두 판 아래에 형세(루트 Q 를 사람 쪽에서 (Q + 1) / 2, 사람끼리면 선수 쪽)를 숫자 없이 막대로 보인다. 왼쪽 끝이 "나"(사람끼리면 ▲), 오른쪽 끝이 "AI"(▽)이고 경계가 가운데 선에 있으면 50:50 이다. 상대 말(지금 둘 차례가 아닌 쪽)을 누르면 그쪽 차례라면 갈 칸을 붉게 보인다(`Gungi.piece_moves`, 화면용). 버튼은 누르는 동안 내려앉고 버튼 위에서 뗄 때 동작한다. 지금까지 둔 수(기보)는 화면에 적지 않는다(`PlaySession.log` 에만 남는다). 고른 내 말을 갈 칸에 마우스로 올리면 둔 뒤의 모습을 반투명하게 미리 보인다(잡기·쌓기가 둘 다 되면 잡기). 추천수 탐색은 국면마다 스레드 하나에서 돌고, 국면이 바뀌면 다음 20번에서 멈춘다(미니 1600번에 GPU 1.7초, CPU 24초, 2026-12-02). 루트 Q 는 `SearchResult.value` 이고 Gumbel 은 같은 정의(루트 평가와 방문의 평균)다.
- `uv run python -m scripts.make_puzzles` — 풀이에서 둘 차례인 쪽이 반드시 이기는 판(2수 이상)을 이기는 수를 찾기 어려운 정도로 초급·중급·고급 50판씩 뽑아 `puzzles/` 에 저장한다(git 제외, 약 3분). 있으면 `scripts.play` 의 나노 군의에서 "묘수풀이" 로 풀 수 있고 상대는 난이도 단계에서 고른다. 룰 엔진이나 풀이를 바꾸면 다시 만든다.
- `uv run python -m scripts.benchmark` — 나노(`nano-long` 660세대)·미니(학습하지 않은 고정 시드 신경망)의 자가 대국 한 세대와 학습을 세 번 재어 가장 빠른 값을 JSON 한 줄과 표로 찍는다. `--workers 1 2 4`·`--self-play-device cuda cpu` 는 여럿을 차례로 잰다. `--profile` 은 룰 엔진·MCTS 트리·게임 어댑터·torch·학습의 몫(작업자 1개). 컴퓨터를 비워 두고 재고, 결과는 `docs/speedup.md` 에 적는다.
- 탐색 AI(`eval/alphabeta.py`, ADR-0010)는 깊이 고정 negamax 알파베타이고 잎은 말 가치의 합이다(`scripts/shared/material.py`, 탑 아래 말 포함). 루트의 동점은 시드로 고르고 수 순서는 결과를 바꾸지 않는다. `grade`·`rate` 의 `--search-depths 1 2 3` 으로 상대·참가자로 더한다. 말 가치표는 후보끼리의 리그 `uv run python -m scripts.compare_piece_values --workers 8`(연습 시작 판, 깊이 1·2, 규칙은 ADR-0010)로 고르고 Optuna 로 고르지 않는다. ADR-0011 의 배치에서 고른 값은 兵 1·槍 3·大 6 이다. 바꾸면 상대 패널이 바뀌어 그 전의 Optuna 점수와 비교하지 않는다.
- `uv run python -m scripts.measure_search --workers 8` — 탐색 AI 깊이마다 수당 시간(`--game`, 기본 미니. 초기 국면과 시험 시작 판 몇 개)과 시험 시작 판에서 랜덤 AI 상대 자리마다의 성적을 JSON 한 줄씩 찍는다. 결과는 ADR-0010 의 완료 기준 1 에 적는다. 컴퓨터를 비워 두고 잰다.
- `uv run python -m scripts.train --game mini-gungi --generations <N> --device cuda --wandb online` — 학습만 한다. `--method gumbel` 로 방식을 고르고, 하이퍼파라미터는 `scripts.shared.overrides` 의 이름을 옵션으로 덮어쓴다(`--learning-rate`, `--c-scale` 등. `--c-scale` 은 자가 대국에만). `--self-play-workers`·`--wandb-name` 도 있다. 6단계의 학습 방법 M1~M8 도 옵션이다(`.scratch/training-methods/issues/` 의 01·02). **미니·미들 군의 학습은 M1~M7 을 항상 켠 채가 기본이다**(소유자 결정 2026-12-04, ADR-0013 §11. M5 는 Gumbel 일 때, M8 은 신경망 설정). 끄려면 0 을 준다. 나노·틱택토는 꺼져 있다. 아래 숫자가 켠 첫 값이다: `--soft-policy-weight 8`(M1), `--opponent-policy-weight 0.15`(M2), `--short-value-weight 0.6 --short-value-horizons 3,10`(M3), `--value-mix 0.25`(M4, 루트 Q 가 아니라 탐색 가치를 섞는다), `--surprise-fraction 0.5`(M5, Gumbel 에만, 무게의 평균은 대국마다), `--learning-rate-decay-generations <N> --learning-rate-final-fraction 0.1`(M6, 세대 수와 따로 정한다), `--weight-average-decay 0.999`(M7, 자가 대국과 체크포인트가 평균을 쓰고 학습 초반에는 더 빨리 따라간다), `--blocks 6 --channels 96`(M8). M9~M12 는 넣었다가 2026-12-03 에 지웠다(02 의 Comments). 적은 숫자는 첫 값이고 Elo 로 고른 것이 아니다. 설정 항목이 바뀌어 M9~M12 를 지우기 전(2026-12-03)의 `resume.pt` 는 이어 할 수 없고, M3~M5·M7 의 계산을 바꾸며 `METHODS_VERSION`(`scripts/shared/training.py`)을 2 로 올려 그 전 코드의 `resume.pt` 도 이어 할 수 없다. 예전 체크포인트의 채점과 대국은 그대로 된다. 끊긴 학습은 같은 명령에 `--checkpoint-dir <폴더> --resume` 을 붙여 마지막 저장 세대부터 `--generations` 세대까지 잇는다(`scripts.verify_nano` 도 같다). 체크포인트를 남길 때마다 같은 폴더의 `resume.pt` 에 세대·optimizer·학습 난수·설정 해시·wandb run id(가중치 평균을 켰으면 평균 내지 않은 가중치도)를 덮어쓰고, 설정(세대 수·장치 밖)이 다르면 멈춘다. wandb 는 같은 run 을 잇고, 저장 세대 뒤의 step 이 이미 적혀 있으면 새 run 에 같은 step 부터 적는다. 리플레이 버퍼는 저장하지 않아 이어 한 학습은 끊기지 않은 학습과 가중치가 다를 수 있다 (ADR-0010). `optimize`·`tune`·`compare_methods` 는 이어 하지 않는다.
- 자가 대국은 작업자 프로세스(`TrainingConfig.self_play_workers`, 나노 8·미니 4, 미들 1, 틱택토 1)에 나눠 둔다. 미들은 Rust 에서 작업자 1 이 가장 빨라 1 이다(Optuna 도 1, `docs/speedup.md` 의 "학습 시간 줄이기"). 작업자마다 torch 스레드 1개와 CUDA 컨텍스트를 쓴다. `optimize`·`tune` 을 여러 터미널에서 띄우면 터미널마다 작업자가 뜨므로 코어 수를 넘지 않게 한다.
- 시작 국면의 이론값은 **무승부** 이고 지지 않는 첫 수는 `c2-c1^` 하나다. 그래도 검증은 시작 국면이 아니라 시험 판으로 하고, 자가 대국도 도달 가능한 여러 판에서 시작한다.
- `uv run python -m scripts.nano_trials` — 풀이에서 시험 판을 뽑아 층마다의 개수와 지문을 찍는다. 층·개수·시드를 바꾸면 ADR 을 고친다.
- `engine/`, `games/mini_gungi.py`·`nano_gungi.py`, `eval/`(solver·완벽한 상대·시험 판), `scripts/solve_nano.py`·`nano_trials.py`·`shared/solution.py`·`shared/trials.py` 를 바꾸면 `-m from_scratch` 를 다시 돌린다. CI 는 나노 군의를 풀지 않는다.

### 미들 군의의 학습 (7단계, ADR-0013)

- `uv run python -m scripts.train --game middle-gungi --method gumbel --generations <N> --device cuda --wandb online` — 10x128 신경망으로 학습한다. 첫 값은 미니에서 옮긴 것이고 고른 값이 아니다(티켓 04 에서 고른다). 2세대 시험에서 세대마다 약 40초, 메모리 약 7.5GB 였다(리플레이 버퍼가 다 차면 약 3GB 더 든다고 계산했다).
- 정책 출력의 모양은 `--policy-head planes|products` 로 고른다(미들 기본 `planes`, 나노·미니는 `flat`). 체크포인트를 읽을 때는 가중치에서 알아낸다.
- 학습 샘플은 합법수의 자리만 저장한다(`TrainingSample.policy`). 모든 게임이 같고, 같은 시드의 학습 결과는 줄이기 전과 같다.
- 시작 판은 `scripts/shared/middle_openings.json` 의 수순을 다시 둔다. **규칙을 바꾸면** `uv run python -m scripts.draw_openings --game middle-gungi --workers 16`(약 25분)으로 다시 뽑고 `scripts/shared/openings.py` 와 ADR-0013 의 지문을 고친다.
- 말 가치는 `scripts.compare_piece_values --game middle-gungi` 의 리그로 골랐다(big-sliders). 손패의 말도 센다.
- 군의(미니·미들)의 자가 대국 평가와 학습은 기본이 bfloat16 이다(`TrainingConfig.precision`, CUDA 에서만, 가중치·손실은 float32, 소유자 결정 2026-12-04, ADR-0008 의 고침). 한 세대가 1.8배 빨라진다. fp32 와의 학습 비교는 하지 않았다. `--precision fp32|bf16` 으로 바꾼다(나노·틱택토 기본은 fp32). 채점·`rate`·대국 화면은 fp32 다.
- `--self-play-engine rust` 로 자가 대국을 Rust 로 둘 수 있다(2026-12-04). 손패는 Rust 에서 판 뒤에 붙는 칸 둘에 담는다(ADR-0012). 손패가 다른 국면은 답 기억에서도 다른 국면이다. `scripts.benchmark --game middle-gungi` 로 잰다(기본 측정 대상은 아니다).
- 탐색 AI 깊이 1 이 랜덤 AI 를 모두 이겨 둘의 차이를 잴 수 없다. Elo 는 `scripts.rate --game middle-gungi --method gumbel --search-depths 1 2 3 --weak-search` 로 재서 약한 탐색 AI(깊이 1 의 90%·50%, 깊이 2 의 10%)로 사이를 잇는다. 이어서 잰 차이는 바로 두어 잰 차이보다 작게 나올 수 있어, 같은 방법으로 잰 점수끼리만 비교한다. 미니에는 쓰지 않는다.

### Rust 자가 대국 (6단계, ADR-0012)

- `uv run python -m scripts.build_rust` — 컴파일한 모듈 `gungi_rust` 를 빌드해 지금의 파이썬 환경에 넣는다(Windows·리눅스 같은 명령). Rust(`rust-toolchain.toml` 의 버전)와 maturin(`uv tool install maturin==1.16.0`)이 있어야 하고, 설치한 stable 이 같은 버전이면 그것을 쓴다. `--offline` 은 crate 를 내려받지 않는다. `uv sync` 는 이 모듈을 지우므로 다시 빌드한다(`uv run` 은 지우지 않는다).
- `scripts.train --self-play-engine rust` 로 고른다. 기본은 Python 이고, 군의의 Gumbel 자가 대국만 Rust 로 둔다. 같은 시드·같은 신경망에서 같은 수를 둔다. `TrainingConfig.self_play_engine` 이 학습 기록에 남고 엔진을 바꾸면 이어 하지 못한다(기본은 해시에 넣지 않아 예전 `resume.pt` 를 이을 수 있다). PUCT·틱택토·채점·대국 화면은 Python 이다.
- **규칙·신경망 입력·Gumbel 탐색·답 기억은 Python 과 `rust/` 두 곳에 있다.** `engine/rules.py`·`engine/position.py`·`games/mini_gungi.py`·`ai/gumbel.py`·`ai/self_play.py`·`ai/batched.py` 의 계산을 바꾸면 `rust/src/` 도 함께 고치고 다시 빌드해 `tests/test_native.py` 를 돌린다. 이 테스트는 모듈이 없으면 로컬에서 건너뛰고 CI 에서는 실패한다. 사거리 표와 변형 설정은 Python 이 넘기므로 `engine/movement.py` 만 고친다.
- `scripts.benchmark --method gumbel --engine python rust` 로 속도를 견준다. 미니(B 1020세대, 탐색 40, 200판)의 자가 대국은 작업자 2 에서 16.8 → 3.5초였고, Rust 는 작업자 1 이 더 빠르다(2.8초). 그 뒤 CUDA graph 를 판 수별(8·16·32·64)로 나눠 작업자 1 이 2.4초다 (`docs/speedup.md`).

### 탐색 방식 (4단계)

- 탐색 방식은 PUCT(`ai/mcts.py`)와 Gumbel(`ai/gumbel.py`, mctx `gumbel_muzero_policy` 와 같은 계산)이다. 자가 대국은 `SelfPlayConfig.gumbel` 이 있으면 Gumbel 이고, 루트 노이즈·`exploration_moves` 와 함께 쓰면 만들 때 `ValueError` 다. `scripts.shared.setups.with_method` 가 게임 설정을 Gumbel 로 바꾼다. 게임마다의 하이퍼파라미터는 모두 PUCT 이고, Gumbel 고유 값(`GUMBEL`, 평가용 `EVALUATION_GUMBEL` 은 노이즈 0)은 `scripts/shared/hyperparameters.py` 한 곳에 있다.
- 평가 쪽은 `--method`(기본 `puct`)로 고른다: `scripts.grade`, `scripts.verify_tictactoe`, `scripts.benchmark`(여럿이면 차례로 잰다). `scripts.shared.players` 의 AI 도 `method` 를 받는다. 대국 화면의 추천수·형세와 난이도의 아래 단계는 PUCT 다. 난이도의 맨 위 신경망 단계는 Elo 를 잰 방식으로 둔다(미니는 Gumbel).
- `uv run python -m scripts.verify_tictactoe --method gumbel` — Gumbel, 탐색 50 으로 처음부터 학습해 PUCT 와 같은 기준(선수·후수 각 100판 무패)으로 잰다. 2026-11-29 에 통과했다(학습 시드 0, 가치 일치율 0.89). 초기 국면에서만 시작하면 temperature 가 없어 드문 국면을 겪지 못해 시드 0·1 이 후수에서 졌고(일치율 약 0.28), 자가 대국의 75% 를 도달 가능한 국면에서 시작해 시드 0~2 가 무패였다 (`TICTACTOE_GUMBEL_INITIAL_START_FRACTION`, 하이퍼파라미터의 바꾼 기록).
- `uv run python -m scripts.compare_methods --device cuda` — 나노에서 (방식, 탐색 횟수 4·8·16·32·100, 시드 0~2) 30개 실행을 t056 으로 100세대씩 학습하고 연습용 판에서 주 점수(PUCT 50, 100세대)와 보조 점수(각자의 방식·학습 탐색 횟수, 20세대마다)를 채점해 `checkpoints/compare-methods/records.jsonl` 에 한 줄씩 남긴다. 끝난 실행은 건너뛰고, `--methods`·`--simulations`·`--seeds` 로 일부만 고른다. 연습용 판 지문이 ADR-0009 의 값이 아니면 학습 전에 멈춘다. `--decide` 는 기록만 읽어 ADR-0009 의 선택 규칙을 실행하고 고른 방식과 조항을 찍는다(30개가 다 있어야 한다). 시험 판은 규칙을 실행한 뒤에 채점한다.
- 2026-11-29 의 30개 실행에서 규칙이 **조항 1 로 Gumbel** 을 골랐다(탐색 16 주 점수 3시드 평균 176.7 vs PUCT 155.0). 탐색 100 에서는 두 방식이 비슷하고, 같은 탐색 횟수에서 Gumbel 이 느리다. 점수·세대 시간·한계는 `docs/gumbel-comparison-report.md` 에 있다.
- 같은 탐색 횟수(100)에서 Gumbel 의 자가 대국은 나노 2.4배·미니 1.3배 걸린다(나노는 Gumbel 로 학습한 체크포인트, 미니는 학습하지 않은 신경망). 2026-11-30 에 선택 계산을 순수 Python 으로 바꿔 같은 신경망에서 나노 3.6배·미니 1.5배에서 줄였다. 결과는 바꾸기 전 구현과 비트까지 같다(신경망 출력이 유한할 때) (`tests/test_gumbel_cost.py`, `docs/speedup.md` 의 "4단계 뒤" 절). `ai/gumbel.py` 를 바꾸면 이 테스트를 돌린다.

### 틱택토 검증 (2단계, 2026-11-27 통과)

- `uv run python -m scripts.verify_tictactoe` — 처음부터 학습해 완벽한 상대와 둔다. 학습 시드 0 은 선수·후수 각 100판 무패, 가치 일치율 0.79 였다. 100판 중 서로 다른 대국은 선수 5가지, 후수 60가지라 "100판 무패" 가 시험하는 국면은 판 수보다 훨씬 좁다.
- 로컬 CPU(Windows, torch 스레드 1)에서 420초가 걸려 CI 의 5분 기준을 넘는다. CI 는 1세대 스모크 테스트만 돌고(PUCT·Gumbel), 완료 기준은 `uv run pytest -m from_scratch` 로 로컬에서 확인한다. `-m from_scratch` 는 Gumbel 틱택토 학습과 나노 군의 풀이와 그 확인(약 16분)도 함께 돌린다. CI 환경(리눅스)에서는 학습 전체를 재지도 통과시키지도 않았다.
- `ai/`, `games/base.py`, `games/tictactoe.py`, `eval/`(solver·완벽한 상대·harness), `scripts/train.py`·`verify_tictactoe.py`·`shared/setups.py`·`shared/training.py`, 틱택토 하이퍼파라미터를 바꾸면 `-m from_scratch` 를 다시 돌린다. CI 는 학습이 약해지는 변경을 잡지 못한다.

## 원칙

의존 방향은 `ai/` → `games/` ← `engine/` 이다 (ADR-0001).

- `ai/` 가 아는 게임 모듈은 `games.base` 뿐이다. 게임을 고르는 합성 루트는 `scripts/` 다.
- `scripts/` 바로 아래에는 실행하는 명령만 둔다. 명령끼리는 import 하지 않고, 함께 쓰는 코드는 `scripts/shared/` 에 둔다 (import 경계 테스트가 확인한다).
- `native/`(Rust 자가 대국을 Python 에서 쓰는 코드)를 import 하는 것은 `scripts/` 와 테스트뿐이고, 컴파일한 모듈 `gungi_rust` 는 `native/` 만 안다. `ai/` 는 자가 대국을 두는 쪽(`ai.self_play.SelfPlayer`)을 주입받는다 (ADR-0012).
- `eval/`(재는 쪽: 완벽한 상대, 대국 승률, 진단)은 `ai/` 와 `games.base` 만 쓴다. `ai/` 는 `eval/` 을 모른다.
- `engine/` 은 표준 라이브러리와 자기 자신만 쓰는 순수 Python 이다.
- `ui/` 는 합법수와 결과를 게임 어댑터에 묻는다.
- `games/` 와 `ai/` 사이의 판 표현은 `numpy.ndarray` `(C, H, W)` 다. torch 변환·배치·디바이스는 `ai/` 가 맡는다.
- 행동 공간과 텐서 크기는 `Game` 에서 읽는다. 게임과 변형마다 다르다.
- 학습 루프는 로거를 주입받는다. 틱택토 검증은 wandb 없이 돈다.
- `Position` 은 불변이고 해시 가능하며 `apply_move` 가 새 `Position` 을 반환한다. `Game` 에 `undo` 를 두지 않는다. 가변 구현은 측정 후 프로토콜을 만족하는 별개 클래스로 추가하고, 단순 구현과 결과가 같은지 테스트한다.
- 반복 횟수는 `board_key`(판 + 차례, 손패가 있으면 양쪽 손패까지)로 센다. `Position` 동등성은 경로를 포함한다 — 빼면 "같은" 두 국면의 반복 횟수가 달라진다. 그래서 MCTS 는 전치표 없이 트리로 만든다.
- 신경망에 보이는 판은 현재 플레이어 시점의 정규형이다 (ADR-0003).
- 신경망 입력은 현재 국면 하나다. 과거 국면 스택은 쌓지 않는다 — 군의의 이력 의존 규칙은 반복뿐이고 텐서의 평면 한 장이 요약한다.
- 학습 데이터에 거울 증강을 쓰지 않는다. 룰이 대칭이어도 초기 배치가 비대칭이다 (ADR-0005).
- 처음엔 단순하고 정확하게. 속도 최적화는 검증 후 측정하고 진행한다.

## 군의 규칙

규칙을 확인하거나 바꾸려면 `docs/adr/0002`·`0004`·`0006`·`0013` 과 `docs/fixture-review.md`(생성 문서, 출처는 `tests/gungi_fixtures.py`)를 읽는다. 미들 군의의 새 말과 손패 놓기는 `docs/middle-fixture-review.md`(출처는 `tests/middle_fixtures.py`)다. 둘 다 `uv run python -m scripts.fixture_review` 로 만든다.

룰 엔진과 기대 정답을 에이전트가 함께 쓰면 같은 오해가 양쪽에 들어간다. 그래서 새로 쓰거나 바꾼 fixture 는 사람의 검토를 받는다.

1단계 검증의 남은 한계: 사람은 한 화면 요약만 검토해 개별 판의 기대 합법수를 확인하지 않았고, 사거리 표는 룰북과 대조하지 않았다 (`.scratch/mini-gungi-engine/issues/08-fixture-review-document.md`).

## 진행 단계

1. 미니 군의 룰 엔진 — 완료
- 1.5. pygame 대국 화면 — 완료 (사람이 직접 두어 규칙 해석 확인)
2. AlphaZero 구현 + 틱택토 검증 — 완료
- 2.5. **나노 군의 검증** — 완료 기준(200/200)을 넘지 못한 채 열어 두고 5단계로 넘어갔다 (2026-11-30). 나노 군의(`docs/nano-state-space.md`)를 완전 탐색으로 풀고 그 답에 대어, 5×5 에 연산을 쓰기 전에 탑·단수 제약·쌓기 인코딩의 버그를 잡는다. 미니 군의와 같은 엔진·같은 인코딩 방식이며 크기는 판을 따른다. 槍 은 여기서 검증되지 않는다.
3. **속도 개선** — 완료 (2026-11-29). 두는 수를 바꾸지 않는 변경만 넣는다 (ADR-0008). 동시 진행·배치 추론·답 기억·CUDA graph·룰 결과 기억은 2.5단계 중에 앞당겨 넣었다. 3단계에서 측정 명령, 작업자 프로세스, 반복 횟수·해시를 앞선 국면에서 이어 세기를 넣었고, conv-BN 합치기·`torch.jit`·학습 쪽·`encode` 의 평면 기억·MCTS 트리 배열화·가변 Position·Zobrist 는 재 보고 넣지 않았다. 세대 시간은 나노 2.7배·미니 1.4배 줄었다 (`docs/speedup.md`). 끝의 프로파일에서 룰 엔진만은 나노 12%·미니 15%, 룰 + 트리는 나노 40%·미니 27% 다. 기준(30%)을 넘는 것은 나노의 룰 + 트리뿐이라 Rust 엔진을 제안했고, 만들지는 미니를 학습한 체크포인트로 다시 잰 뒤(5단계) 정하기를 권했다 — 만들면 `engine/` 순수 Python 원칙의 예외라 ADR 을 쓴다
4. **Gumbel AlphaZero** — 완료 (2026-11-30). 나노에서 PUCT 와 비교해 ADR-0009 의 규칙으로 **Gumbel** 을 골랐다 (`docs/gumbel-comparison-report.md`). 튜닝 없이, 나노에서의 결론이라 잠정이다
5. **미니 군의 학습** — 완료 (2026-12-02). 기준은 시험 시작 판에서 랜덤 AI 상대 선수·후수 각 100판 전승(무승부도 실패. 탐색 AI 깊이 1 이 이미 98·99판을 이겨 98판에서 올렸다)과 탐색 AI 상대 Elo 측정이다. 세대별 Elo 상승은 소유자 결정으로 지웠고, 랜덤 AI 점검은 정해진 형식으로 재지 않고 소유자 결정으로 통과 처리했다(연습·시험 시작 판의 다른 측정에서 모두 전승). 미니 Optuna 뒤 두 설정을 하루 학습해 패널 점수로 B 를 골라 `MINI_GUNGI_*` 에 넣었다. B 1020세대는 탐색 AI 깊이 3 보다 Elo 약 260 높고, 100세대 근처부터 오름이 느려졌다. 탐색 방식은 **Gumbel** 이다 (ADR-0010, `docs/mini-training-report.md`)
6. **학습 최적화** — 미니 군의의 Elo 를 더 높이는 학습 방법을 먼저 찾고, 그 뒤에 자가 대국을 Rust 로 옮기고(티켓 03), 이어서 신경망의 합성곱과 행렬곱을 빠르게 해(티켓 04) 학습 시간을 줄인다(두는 수를 바꾸지 않는 변경, ADR-0008). 먼저 방법 12가지를 구현하고, Elo 비교는 그 뒤에 정한다 (`.scratch/training-methods/spec.md`)
7. **미들 군의**(7×7, `middle-gungi`) 구현 및 학습 — 손패 놓기를 Python 과 Rust 에 더한다. 설계는 2026-12-03 에 정했다 (`.scratch/middle-gungi/spec.md`, ADR-0013). 규칙과 사람끼리 두는 화면(티켓 01)은 2026-12-03 에 끝났다(소유자 검토 포함). Python 학습 준비(티켓 02)의 코드도 2026-12-03 에 들어갔다. Rust 에 손패 놓기를 더한 것(티켓 03)도 2026-12-04 에 들어갔다 — 미들 군의도 `--self-play-engine rust` 로 두고 Python 과 같은 수를 둔다(자가 대국 4.1배, `docs/speedup.md`)
8. **9×9 입문 룰**(고정 배치) 구현 및 학습
9. **9×9 자유 배치** 구현 및 학습 — 신경망은 몸통 하나에 놓기와 옮기기 출력을 나누기를 추천한다 (`.scratch/nine-gungi/spec.md`)

2026-12-03 에 신경망 계산 빠르게 하기를 6단계의 Rust 뒤에 넣고 9단계를 새로 넣었다.

2026-12-02 에 6·7단계를 새로 넣고 9×9 입문 룰을 6단계에서 8단계로 옮겼다. 그 전에 쓴 글의 "6단계" 는 9×9 입문 룰이다.

2026-11-29 에 순서를 바꿨다. 미니 군의 학습(이전 3단계)을 속도 개선(이전 4단계)과 Gumbel(이전 5단계) 뒤로 미뤘다. 이 날짜 전의 ADR·`.scratch` 티켓·리뷰에 나오는 3~5단계는 이전 번호다.

## 평가

- Elo 기준점: 랜덤 AI = 0, **탐색 AI**(알파베타), 이전 세대 체크포인트들과의 대국
- 랜덤 AI 90% 는 버그가 있어도 통과하는 약한 기준이다. 탐색 AI 상대 Elo 를 같이 본다.
- 로거로 학습 손실, 자가 대국 통계, Elo 를 기록한다.
- Elo 비교는 같은 종료 규칙 안에서만 유효하다. 종료 규칙을 바꾸면 기록에 버전을 남긴다 (ADR-0004).

## Agent skills

### Issue tracker

이슈는 저장소 안 `.scratch/<feature-slug>/` 의 마크다운 파일로 산다. `docs/agents/issue-tracker.md` 참조.

### Triage labels

다섯 개 표준 triage 역할을 그대로 쓴다. `docs/agents/triage-labels.md` 참조.

### Domain docs

단일 컨텍스트: 저장소 루트의 `CONTEXT.md` 와 `docs/adr/`. `docs/agents/domain.md` 참조.
