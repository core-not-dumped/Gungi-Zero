# 학습률 스케줄러: Gumbel AlphaZero / MuZero 학습에서는 어떻게 쓰는가 (조사, 2026-12-01)

대상은 5단계(미니 군의 학습)다. 미니 Optuna 가 도는 중이라 코드는 바꾸지 않았고 학습·테스트도 돌리지 않았다. `optuna/` 와 `checkpoints/` 는 건드리지 않았다. 이 문서는 **돌고 있는 실험을 바꾸자고 권하지 않는다.**

표시: **[자료]** 는 아래 출처에서 읽어 확인한 것, **[저장소]** 는 이 저장소의 코드·문서에서 확인한 것, **[계산]** 은 이 문서의 산수, **[추정]** 은 확인하지 않은 판단이다. 출처 번호는 [끝의 목록](#출처)이다.

## 요약

1. **Gumbel 논문에는 학습률 값도 시간표도 적혀 있지 않다** (읽은 변환본 기준). 옵티마이저가 Adam 이라는 것과, 하이퍼파라미터는 "대체로" 최신 MuZero 실험(2021, MuZero Unplugged)을 따른다는 말이 있다 [5]. 그 2021 논문은 Adam(분리 weight decay), 1e-4 에서 100만 배치에 걸쳐 0 으로 가는 cosine 이다 [6]. Gumbel 실험이 이 값을 그대로 썼다는 것은 **[추정]** 이다.
2. AlphaGo Zero·AlphaZero·보드 게임 MuZero 는 모두 SGD(모멘텀 0.9 계열)와 **감쇠**를 썼다. 앞의 둘은 계단식, MuZero 의사코드는 지수 감쇠다 [1]~[4]. 수십만~100만 스텝 규모의 값이다.
3. 구현은 갈린다. pgx 의 Gumbel AlphaZero 예제는 Adam 1e-3 **고정** [8]. LightZero 의 보드 게임 Gumbel 설정은 Adam 0.003 **고정**, 기본값과 Atari 는 SGD 0.2 계단식이다 [9]. MiniZero 는 계단식 코드가 있지만 경계가 100만 스텝이라 논문의 6만 스텝에서는 작동하지 않는다 **[계산]** [10][11]. OpenSpiel 의 AlphaZero 는 고정이다 [15].
4. 감쇠의 효과를 보인 자료는 대규모 바둑의 **끝부분 낮춤**(KataGo)이 대표적이다 [13]. 짧은 학습이나 작은 판에서 "고정 대 감쇠" 를 시드를 갖춰 비교한 AlphaZero 계열 자료는 **찾지 못했다.** ELF OpenGo 는 더 낮춰도 나아지지 않고 불안정해진 경우를 보고한다 [12].
5. 이 저장소에 넣는다면 **세대 번호(또는 누적 스텝)의 순수 함수**로 학습률을 정하고, 기준 길이를 `--generations` 와 따로 설정에 두는 방식이 이어 학습과 가장 잘 맞는다 **[추정]**. `TrainingConfig` 에 항목을 더하면 `config_hash` 가 바뀌어 그 전의 `resume.pt` 를 이을 수 없다 **[저장소]**.
6. 작업자 프로세스는 디스크의 코드를 다시 읽으므로, 실험이 도는 동안에는 이 체크아웃의 코드를 고치지 않는다 **[추정]**.

## 1. 학습률 스케줄러와 흔한 종류

**[자료]** 학습률 스케줄러는 학습 중에 옵티마이저의 학습률을 바꾸는 객체다. PyTorch 에서는 `optimizer.step()` 뒤에 `scheduler.step()` 을 부르고, 대부분은 이어 붙일 수 있다 [16]. 아래는 이 저장소에 설치된 torch 2.15.0 의 `lr_scheduler.py` 설명문에서 읽은 것이다 [17].

| 종류 | 클래스 | 하는 일 | 눈여겨볼 점 |
| --- | --- | --- | --- |
| 계단식(piecewise constant) | `StepLR`, `MultiStepLR` | 일정 간격 또는 정한 지점마다 `gamma`(기본 0.1)배 | `milestones` 는 절대 번호다 |
| 지수 감쇠 | `ExponentialLR` | `step()` 마다 `gamma` 배 | |
| 선형 | `LinearLR` | 곱수를 `start_factor`(기본 1/3)에서 `end_factor`(기본 1)로 `total_iters`(기본 5) 동안 선형 변화 | 올리면 워밍업, 내리면 감쇠 |
| 다항 | `PolynomialLR` | `total_iters` 동안 다항식으로 감쇠 | |
| cosine | `CosineAnnealingLR` | 초깃값에서 `eta_min` 까지 반 주기 cosine | `T_max` 가 필요하다. 재시작은 없다. **[계산]** 식이 주기 함수라 `T_max` 를 넘겨 부르면 다시 올라간다 |
| cosine 재시작 | `CosineAnnealingWarmRestarts` | 주기마다 다시 올린다 | |
| 워밍업 조합 | `SequentialLR`, `LambdaLR` | 구간별로 스케줄러를 바꾸거나 임의의 함수를 곱한다 | 워밍업은 전용 클래스가 아니라 `LinearLR` 등을 앞에 붙여 만든다 |
| one-cycle | `OneCycleLR` | 낮게 시작해 `max_lr` 까지 올린 뒤 훨씬 낮게 내린다. 배치마다 부른다 | 기본 `pct_start=0.3`, `div_factor=25`, `final_div_factor=1e4`. `total_steps` 를 넘기면 `ValueError`. 기본값 `cycle_momentum=True` 는 Adam 에서 `beta1` 을 함께 움직인다 |
| 지표 기반 | `ReduceLROnPlateau` | 지표가 정체하면 낮춘다 | 지표가 필요하다 |

**[자료]** 저장과 복원: 스케줄러의 `state_dict` 는 옵티마이저를 뺀 속성이다. `LambdaLR` 에 준 일반 함수·람다는 저장되지 않는다. 복원할 때는 스케줄러를 먼저 만들고 그다음 `optimizer.load_state_dict` 를 불러야 저장한 학습률이 덮이지 않는다 [17].

## 2. 원 논문들이 쓴 것

| 방법 | 옵티마이저 | 학습률 시간표 | 그 밖 | 출처 |
| --- | --- | --- | --- | --- |
| AlphaGo Zero (자가 대국 RL) | SGD, 모멘텀 0.9 | 0~40만 스텝 1e-2, 40만~60만 1e-3, 60만 이후 1e-4 | 배치 2,048, L2 1e-4 | [1] 본문 "Optimisation", Extended Data Table 3 |
| AlphaZero 2017 | AGZ 와 같음 | 0.2 에서 세 번 낮춤(0.02, 0.002, 0.0002). 시점은 적지 않음 | 70만 스텝, 배치 4,096 | [2] "Configuration" |
| AlphaZero 2018 (사전 공개본) | AGZ 와 같음 | 같은 값. 체스·장기는 10만·30만·50만 스텝 뒤, 바둑은 0·30만·50만 스텝 뒤 | 70만 스텝, 배치 4,096 | [3] "Configuration" |
| MuZero 의사코드 | SGD, 모멘텀 0.9 | `lr_init * 0.1^(step / lr_decay_steps)` | 100만 스텝, weight decay 1e-4 | [4] |
| Gumbel AlphaZero/MuZero (ICLR 2022) | Adam | **적혀 있지 않음** | 아래 | [5] |
| MuZero Unplugged (2021) | Adam, 분리 weight decay 1e-4 | `lr_init=1e-4`, 100만 배치에 걸쳐 cosine 으로 0 | 배치 1,024 | [6] Appendix D |

**[자료]** MuZero 의사코드의 게임별 값 [4]:

| 설정 | `lr_init` | `lr_decay_steps` | 배치 | 100만 스텝 끝의 학습률 **[계산]** |
| --- | ---: | ---: | ---: | ---: |
| 바둑 | 0.01 | 40만 | 2,048 | 약 3.2e-5 |
| 체스 | 0.1 | 40만 | 2,048 | 약 3.2e-4 |
| 장기(shogi) | 0.1 | 40만 | 2,048 | 약 3.2e-4 |
| Atari | 0.05 | 35만 | 1,024 | 약 6.9e-5 |

MuZero 논문 본문(arXiv 판)은 100만 배치(보드 2,048, Atari 1,024)를 적는다 [7]. 읽은 텍스트에서 학습률 값은 찾지 못해, 위 값은 의사코드의 것이다.

AGZ 의 지도 학습 열은 1e-1 에서 1e-5 까지의 다른 시간표라 위 표에 넣지 않았다 [1].

### 2.1 Gumbel 논문이 실제로 말하는 것

**[자료]** 읽은 변환본 [5] 에서:

- 7절의 비교 기준 MuZero 는 "최신판(Schrittwieser 외, 2021)" 이고 ResNet v2 블록과 Adam 을 쓴다.
- Appendix F 는 대체로 최신 MuZero 실험(2021)과 맞는 하이퍼파라미터를 썼다고 하고, MuZero 의사코드(2020)가 공개돼 있다고 덧붙인다. Atari 절은 신경망 크기와 하이퍼파라미터가 Schrittwieser 외(2021)의 MuZero 설정과 같다고 한다.
- 따로 적는 것은 탐색 쪽(c_visit 50, c_scale 1.0, Atari 0.1, Dirichlet 노이즈 없음, 첫 30수 탐험), 신경망 구조, TPU 속도 표다.
- 변환본 전체에서 "learning rate" 라는 글자는 0번 나온다.

**[추정]** 그러므로 "Gumbel AlphaZero 의 학습률 시간표" 라고 인용할 값은 이 논문 자체에는 없다. 2021 논문의 cosine 을 따랐을 가능성이 크지만, "대체로" 라는 단서가 있고 2021 논문의 값을 바둑·체스 실험에 그대로 썼는지는 확인할 수 없다.

## 3. 구현들이 코드에서 하는 것

커밋은 2026-12-01 에 확인한 각 저장소의 최신 것이다.

| 구현 | 옵티마이저·초깃값 | 시간표 |
| --- | --- | --- |
| mctx | 없음 | 탐색 라이브러리다. `examples/` 의 두 파일은 데모이고 학습률·옵티마이저 코드가 검색되지 않는다 |
| pgx `examples/alphazero` (Gumbel) | `optax.adam`, 0.001 | 고정 |
| MiniZero | 코드 기본 SGD 0.02 (논문 표는 0.1) | `StepLR(step_size=1000000, gamma=0.1)` |
| LightZero Gumbel 보드 설정 | Adam 0.003 | 고정 (`piecewise_decay_lr_scheduler=False`) |
| LightZero Gumbel 기본값·Atari | SGD 0.2 | 계단식 1, 0.1, 0.01 |
| KataGo | SGD(선택지 있음), 샘플당 학습률 | 워밍업 + 사람이 정하는 배율 |
| ELF OpenGo | SGD, 모멘텀 0.9 | 1e-2 → 1e-3 → 1e-4 |
| Minigo | 모멘텀 SGD | 계단식 |
| OpenSpiel AlphaZero | Adam(W), 1e-3 | 고정 (읽은 파일에 시간표 없음) |
| alpha-zero-general (Othello) | `optim.Adam` 기본값(0.001) | 고정. `train` 을 부를 때마다 옵티마이저를 새로 만든다 |

### 3.1 mctx 와 pgx

- **[자료]** mctx 저장소에는 학습 루프가 없다. README 는 학습 예로 pgx 의 AlphaZero 예제를 가리킨다 (커밋 `428bfb7`) [18].
- **[자료]** pgx `train.py` (커밋 `87278d2`): `learning_rate: float = 0.001`, `optimizer = optax.adam(learning_rate=config.learning_rate)`. 같은 설정의 다른 값은 `env_id="go_9x9"`, `max_num_iters=400`, `selfplay_batch_size=1024`, `max_num_steps=256`, `training_batch_size=4096`, `num_simulations=32`. README 는 원 AlphaZero·Gumbel AlphaZero 와 학습 세부가 조금 다르다고 밝힌다 [8].
- **[계산]** 기본값이면 반복마다 262,144 / 4,096 = 64 업데이트, 400회에 25,600 업데이트다.

### 3.2 LightZero (커밋 `003772d`)

- **[자료]** 정책 기본값 [9]:
  - `lzero/policy/gumbel_muzero.py`: `optim_type='SGD'`, `learning_rate=0.2`, `piecewise_decay_lr_scheduler=True`, `threshold_training_steps_for_final_lr=int(5e4)`. 곱수는 `1 if step < max_step * 0.5 else (0.1 if step < max_step else 0.01)`.
  - `lzero/policy/gumbel_alphazero.py`: 같은 SGD 0.2, 문턱 `int(5e5)`. 곱수는 `1 if step < max_step * 0.33 else (0.1 if step < max_step * 0.66 else 0.01)`.
  - `lr_scheduler.step()` 은 학습 갱신마다 부른다. 곧 절대 학습 스텝 기준이다.
- **[자료]** 게임 설정 [9]: `gomoku_gumbel_alphazero_bot_mode_config.py`, `gomoku_gumbel_muzero_bot_mode_config.py`, `tictactoe_gumbel_muzero_bot_mode_config.py`, `lzero/agent/config/gumbel_muzero/tictactoe_play_with_bot.py` 는 모두 `optim_type='Adam'`, `learning_rate=0.003`, `piecewise_decay_lr_scheduler=False`. `atari_gumbel_muzero_config.py` 는 SGD 0.2, 시간표 켬.
- **[자료]** `gumbel_muzero.py` 의 주석은 보드 게임에서 고정 0.003 이면 Adam 이 SGD 보다 낫다고 적는다. 근거 실험은 그 파일에 없다.

### 3.3 MiniZero (커밋 `06bcbef`)

- **[자료]** `configuration.cpp`: `learner_optimizer="SGD"`, `learner_learning_rate=0.02`, `learner_momentum=0.9`, `learner_weight_decay=0.0001`, `learner_training_step=500`. 도움말은 SGD 0.02, Adam·AdamW 0.001 을 보통 값으로 든다 [10].
- **[자료]** `train.py`: `StepLR(self.optimizer, step_size=1000000, gamma=0.1)`, 갱신마다 `scheduler.step()`. 이어 할 때는 옵티마이저 상태를 읽은 뒤 `param_groups[0]["lr"]` 을 설정값으로 덮고 스케줄러 상태를 읽는다 [10].
- **[자료]** 논문 Table II: 보드·Atari 모두 SGD, 학습률 0.1, 모멘텀 0.9, weight decay 1e-4, 300 반복, 학습 6만 스텝. AlphaZero·Gumbel AlphaZero 는 9×9 바둑과 8×8 Othello 에 적용했고 Gumbel 은 탐색 2·16 으로 학습했다 [11].
- **[계산]** 6만 < 100만이라 이 규모에서는 낮춤이 한 번도 일어나지 않는다. 논문의 0.1 과 코드 기본 0.02 는 다르다. 이유는 확인하지 않았다.

### 3.4 KataGo, ELF OpenGo, Minigo

- **[자료] KataGo 논문** [13]: SGD 모멘텀 0.9, 배치 256, 샘플당 6e-5. 처음 500만 샘플은 낮게(2e-5, 3분의 1) 두어 초기의 큰 기울기에 따른 불안정을 줄였다. 본 학습의 마지막 신경망은 약 17.5일부터 10배 낮춰(6e-6) 최종 강함을 끌어올렸다. 가중치 감쇠 항을 둔 이유로 BatchNorm 이 가중치 크기를 묶지 못해 유효 학습률이 줄어드는 것을 막는다고 적는다.
- **[자료] KataGo 현재 코드** (`python/train.py`, 커밋 `863fd13`) [14]: 샘플당 `0.00003 * 배율`(AdamW·Muon 은 1.33배를 더 곱함). `-no-lr-warmup` 이 아니면 처음 200만 샘플 동안 1/20 에서 1 까지 계단식으로 올린다. 배율은 `-lr-scale`, 샘플 수 기준의 계단식 `-lr-schedule`, 내보내기 주기에 맞춘 cyclic `-lr-cycle-*`, 샘플 수에 박아 둔 자동 표 중에서 고른다. 기본 배율은 1.0 고정이다. 자가 대국 학습 안내의 예시는 `-lr-scale 1.0` 이다.
- **[자료] ELF OpenGo** [12]: 본 학습은 1e-2 로 50만 미니배치, 이어 1e-3, 1e-4 로 각 50만. 배치 2,048. 공개 스크립트 `start_server.sh` 는 `--opt_method sgd --lr 0.01 --momentum 0.9 --weight_decay 0.0002` 다 (커밋 `e851e78`) [19].
- **[자료] Minigo** (커밋 `6d89c20`) [20]: `dual_net.py` 기본 `lr_rates=[0.01, 0.001, 0.0001]`, 경계 40만·60만. MLPerf 9×9 설정은 0.16 → 0.016(25,000 스텝) → 0.0016(37,500 스텝), 배치 4,096. 19×19 설정은 0.016(처음 128 스텝) → 0.16 → 0.016(10,000) → 0.0016(20,000) 으로 짧은 워밍업이 있다. Gumbel 방식은 아니다.

### 3.5 작은 판의 재현

- **[자료]** OpenSpiel 의 Python AlphaZero 예제는 `learning_rate=1e-3`, `weight_decay=1e-4`, 옵티마이저는 `optax.adam` 또는 `adamw` 다. C++/torch 판도 Adam 에 학습률 하나를 준다 (커밋 `4956843`) [15].
- **[자료]** alpha-zero-general 의 Othello PyTorch 래퍼는 인자 없는 `optim.Adam` 이다 (커밋 `f1a78e0`) [21].
- **[자료]** 작은 게임의 하이퍼파라미터 연구 [22] 는 고정 학습률 0.001·0.005·0.01 을 비교했고 0.001 이 80 반복 무렵 학습 손실이 가장 낮았다고 쓴다. **시간표 비교가 아니고** 지표도 학습 손실이다.
- **[자료, 검색 요약만]** Oracle 개발자 블로그의 Connect Four 연재는 계단식에서 one-cycle 로 바꿔 좋았다고 보고하는 것으로 검색 요약에 나온다 [23]. 본문은 접근이 거부돼(403) 읽지 못했다. 근거로 쓰지 않는다.

## 4. 감쇠가 중요하다는 근거와 주의점

### 4.1 낮춤의 효과

- **[자료] KataGo.** 공개 기록의 마지막 단계에서 학습률을 3.5배, 다시 2배 낮췄고, 저자는 큰 상승이 대부분 학습률 낮춤 덕이라고 분명히 적는다. 40블록 신경망의 표 값은 145.5일 1690 → 150일 1788 → 157일 1919 다 [24]. 그 사이 학습 데이터도 늘었고 외부 데이터 실험이 섞여 있어, 낮춤만의 분리된 비교는 아니다. 수십억 샘플을 학습한 **끝**에서의 효과다.
- **[자료] ELF OpenGo** [12]:
  - 학습 중 모델 강함의 분산이 크고, 학습률을 낮춰도 줄지 않았다.
  - 사다리(ladder) 수 처리는 고정 학습률에서 좋아지다가 낮춘 뒤 나빠졌다가 다시 회복했다.
  - 1e-5 로 200만 미니배치까지 더 학습해도 강함이 거의 늘지 않고 불안정해졌다. 저자는 원인으로 자가 대국 데이터의 다양성 부족(모델이 포화했거나, 낮은 학습률 때문에 거의 같은 모델이 대국을 만듦)을 들고, 낮은 학습률에는 더 큰 버퍼가 필요할 수 있다고 본다.
  - 단계마다 25만 미니배치로 줄여도 비슷했을 수 있다고 쓴다.
- **[자료]** 읽은 AGZ·AlphaZero·MuZero·Gumbel 자료에서 학습률 시간표의 ablation 은 보지 못했다. AlphaZero 계열의 **짧은 학습·작은 판**에서 고정과 감쇠를 비교한 1차 자료도 검색 한 번(확장 모드)과 위 자료에서 찾지 못했다. "없다" 는 증거는 아니다.

### 4.2 비정상(non-stationary) 데이터

- **[자료]** 강화학습의 비정상 문제에서, 정규화 층이 있으면 가중치 노름이 커지는 것이 유효 학습률 감쇠와 같아진다. 이 암묵적 감쇠가 너무 빨라 문제가 되기도 하고, 값 기반 Atari 에이전트(Rainbow)에서는 반대로 감쇠가 필요해 유효 학습률을 고정하면 자주 나빠졌으며, 학습 중반에 끝나는 선형 감쇠가 몇 게임에서 크게 나았다 [25]. AlphaZero 실험이 아니다.
- **[추정]** 자가 대국에서는 신경망이 데이터를 만든다. 학습률을 일찍 크게 낮추면 신경망이 천천히 바뀌어 새 데이터도 천천히 바뀌고, 학습이 일찍 굳을 수 있다. ELF 의 관찰 [12] 이 이 방향이지만 저자도 원인을 확정하지 않았다. 반대로 끝까지 높으면 세대 사이의 흔들림이 남을 수 있다. 지도 학습의 "끝에서 0 으로" 가 그대로 최선이라고 가정하지 않는다.
- **[추정]** "마지막 체크포인트의 점수가 올랐다" 와 "그 시간표로 더 오래 학습해도 낫다" 는 다르다. 감쇠는 남은 학습 능력을 지금의 강함과 바꾸는 면이 있어, 이어 학습할 계획이 있으면 특히 구분한다.

### 4.3 Adam 과 SGD

- **[자료]** 이미지 분류에서 Adam 도 cosine 같은 전역 학습률 곱수의 덕을 크게 볼 수 있고, 시간표를 쓸 때 분리 weight decay(AdamW)가 설정 탐색을 더 쉽게 했다 [26]. 강화학습 결과는 아니다.
- **[자료]** 정규화 층과 L2 를 함께 쓰면 L2 는 가중치 크기를 통해 유효 학습률에 영향을 주며, Adam 은 이 영향을 일부만 없앤다 [27].
- **[저장소]** 우리는 `torch.optim.Adam(lr, weight_decay=1e-4)` 다. L2 가 기울기에 섞이는 방식이고(AdamW 아님) 신경망은 BatchNorm 을 쓰는 ResNet 이다 (`ai/training.py`, `docs/hyperparameter-search.md`).
- **[추정]** AGZ·AZ·MuZero 의 SGD 학습률(0.01~0.2)과 낮추는 시점은 Adam 1e-4~3e-3 에 옮기지 않는다. 옮길 수 있는 것은 "몇 분의 1로 낮추는가" 와 "전체의 어느 지점인가" 정도의 모양이고, 그것도 검증이 필요하다. 학습률만 낮추면 `Adam` 의 L2 와의 비율도 함께 달라진다.

## 5. 이 저장소에서의 의미

### 5.1 지금의 코드

- **[저장소]** 학습률은 `TrainingConfig.learning_rate`(기본 1e-3) 하나이고 스케줄러가 없다. 옵티마이저는 `train` 시작에 한 번 만든다.
- **[저장소] 이어 학습.** `resume.pt` 는 세대, 옵티마이저 상태, 난수, `config_hash`, wandb run id 를 담는다. 스케줄러 상태 자리는 없다. 옵티마이저를 설정의 학습률로 만든 뒤 `load_state_dict` 하므로 **저장된 학습률이 이긴다.** 리플레이 버퍼는 저장하지 않는다 (`ai/training.py`, `ai/checkpoint.py`).
- **[저장소]** `config_hash` 는 `asdict(setup.training)` 전체를 넣고 `generations` 와 `device` 는 뺀다 (`scripts/shared/training.py`). 따라서 (가) `learning_rate` 를 바꿔 이으면 멈추고, (나) `TrainingConfig` 에 항목을 더하면 기본값이어도 해시가 달라져 그 전의 실행을 이을 수 없고, (다) `--generations` 는 바꿔도 이어진다.
- **[저장소]** `scripts.train` 에는 학습률을 덮어쓰는 옵션이 없다.
- **[저장소] 미니 Optuna** (`scripts/optimize.py`, ADR-0010): 학습률 1e-4~3e-3(log), 세대당 스텝 50~400(log). 세대 수는 `round(1,000,000 / (판 수 × 탐색 횟수))`, 최소 4. 25·50·75% 지점에서 싼 상대 넷의 승점을 보고해 `MedianPruner` 가 중단하고, 최종 점수는 마지막 저장 세대 셋의 패널 평균이다. 저장 간격은 `max(1, 세대 // 20)`.
- **[계산]** 시도의 세대 수는 17~625, 총 학습 스텝은 850~250,000 으로 약 300배 벌어질 수 있다. 첫 설정(100세대 × 200스텝)은 20,000 스텝이다.

### 5.2 시간표를 무엇에 대어 정하는가

아래 장단점은 **[추정]** 이다.

| 방식 | 시도 사이의 비교(Optuna) | 이어 학습·하루 학습 | 구현 |
| --- | --- | --- | --- |
| (A) 고정 (지금) | 학습률의 뜻이 모든 시도에서 같다 | 길이를 바꿔도 뜻이 같다 | 없음 |
| (B) 전체 길이의 **비율** (예: 50%·75% 에서 낮춤, cosine) | 세대 수가 17이든 625든 같은 모양. 총 스텝이 달라 높은 학습률로 학습하는 절대 스텝은 다르다 | 전체 길이를 `--generations` 에서 읽으면, 늘려 이을 때 시간표가 **해시 검사에 걸리지 않고** 바뀌어 학습률이 다시 올라간다. 기준 길이는 설정에 따로 두고 그 뒤는 바닥값으로 유지해야 한다 | 순수 함수 하나 + 설정 항목 |
| (C) **절대 세대·스텝** (예: 2만 스텝에서 0.1배) | 짧은 시도는 낮춤에 닿지 않고 긴 시도는 대부분 낮은 학습률이 된다. 판 수·탐색·스텝의 효과와 섞인다 | 이어 학습과 길이 연장에 영향받지 않는다 | 가장 단순 |
| (D) 고정으로 학습한 뒤 **끝에서만** 낮춤 (KataGo 식) | 튜닝은 지금 그대로 | 언제 낮출지 사람이 정한다. 지금은 다른 학습률로 잇기가 해시에 막힌다 | 허용하는 경로 필요 |
| (E) `ReduceLROnPlateau` | 학습 손실은 타깃이 바뀌어 지표로 약하고, 패널 승점은 비싸고 잡음이 있다 | 상태를 `resume.pt` 에 저장해야 한다 | 가장 복잡 |
| (F) 워밍업 | 짧은 시도에서는 비중이 커진다 | 이어 할 때 버퍼가 비므로 처음부터의 워밍업과 별개로 "재개 워밍업" 을 생각할 수 있다 | 작음 |

### 5.3 중단(pruning)과의 상호작용

- **[계산]** 비율 기준 cosine(끝값 0)이면 학습률 곱수는 25% 에서 0.85, 50% 에서 0.50, 75% 에서 0.15, 90% 에서 0.024, 95% 에서 0.006, 100% 에서 0 이다. 계단식(50%·75% 에서 0.1배씩)이면 25% 보고는 낮추기 전이고 50%·75% 보고는 경계에 놓인다.
- **[추정]** 같은 백분율의 시도는 같은 곱수라 중단 비교는 일관된다. 다만 감쇠의 이득이 뒤에 몰리면 중간 점수가 최종 순위를 덜 예측해, 좋은 설정이 일찍 잘릴 수 있다.
- **[추정]** 최종 점수가 마지막 저장 세대 셋(대략 마지막 10%)의 평균이라, 감쇠가 있으면 거의 얼어 있는 신경망 셋을 재게 된다. 점수의 흔들림은 줄 수 있지만 "더 학습하면 오를 설정" 은 드러나지 않는다. 100세대면 90·95·100세대다.
- **[추정]** 고정 학습률로 고른 최적값이 감쇠 시간표의 최적 초깃값과 같다는 보장은 없다. 보통 감쇠를 넣으면 더 높은 초깃값을 견딜 수 있어, 시간표를 바꾸면 그 study 의 `learning_rate` 는 그대로의 근거가 아니다.
- **[추정]** 시간표를 중간에 넣은 시도는 앞 시도와 견줄 수 없다. `_keep_the_same` 은 패널·방식·시드·계산량만 막으므로 **[저장소]**, 학습 코드의 변경은 study 가 알아채지 못한다.

### 5.4 하루 학습(ADR-0010 의 6번)과의 상호작용

- **[저장소]** 고른 값으로 하루를 학습해 판정하고, Elo 가 오르고 있으면 이어 간다. 이어 간 부분은 판정에 넣지 않는다. 판정 2는 마지막 세대 Elo 가 1/4 지점보다 높은 것이다.
- **[추정]** 하루 학습은 시도(약 1.5시간으로 잡았던 계산량)보다 훨씬 길다. 시도에서 본 고정 학습률의 성적이 그 길이에서도 맞는지는 모른다. 비율 방식이면 하루가 몇 세대가 될지 **시작 전에** 정해야 하는데 세대 시간은 대국 길이에 따라 달라진다. 시간이 먼저 끝나면 낮춘 구간에 닿지 못하고, 세대를 먼저 채우면 일찍 낮아진다.
- **[추정]** 0 까지 내리는 시간표는 "Elo 가 오르면 계속" 과 맞지 않는다. 이을 계획이 있으면 바닥값을 두거나 (D)처럼 낮춤을 마지막에 붙인다.
- **[추정]** 이어 한 직후에는 버퍼가 한 세대뿐인데 세대당 스텝은 같아 같은 샘플을 여러 번 쓴다. 학습률이 높은 구간에서 끊기면 낮은 구간에서보다 영향이 클 수 있다. 재지 않았다.

### 5.5 넣기로 한다면 (실험이 끝난 뒤의 선택지)

모두 **[추정]** 이고 지금 할 일이 아니다.

1. 하루 학습은 우선 **튜닝에서 검증한 것(고정)** 그대로 두는 것이 판정의 해석이 가장 쉽다.
2. 감쇠는 따로 비교한다. 가장 싼 것은 하루 학습의 체크포인트 폴더를 복사해 "그대로" 와 "0.3배 또는 0.1배" 로 같은 길이를 이어 패널 승점·Elo 를 견주는 것이다(D). 한 번의 비교는 시드 하나다.
3. 코드로 넣는다면:
   - 학습률 = f(세대) 인 순수 함수. 옵티마이저 상태를 읽은 **뒤**, 매 세대 학습 전에 `param_groups` 에 넣는다. 그러면 스케줄러 상태를 저장할 필요가 없고 이어 하기에서 값이 같다.
   - torch 스케줄러를 쓰면 `ResumeState` 에 그 상태를 더하고(옛 파일을 읽게 기본값 필요), 만드는 순서를 지킨다 [17].
   - 기준 길이는 `--generations` 와 별개의 설정값으로 두고, 그 뒤는 바닥값을 유지한다.
   - 새 설정 항목이 옛 실행의 `config_hash` 를 바꾸는 문제를 먼저 정한다(예: 기본값인 항목은 해시에서 뺌).
   - 세대마다의 학습률을 기록에 남긴다.
4. 끝나는 시점을 모르는 학습에는 시간표 없는 옵티마이저(schedule-free)라는 선택지도 있다 [28]. 일반 최적화·지도 학습 문제의 결과이고 자가 대국에서의 근거는 읽지 않았다.

## 확인하지 못한 것

- **Gumbel 논문 원본.** 이번에도 OpenReview 는 사람 확인 화면을 띄웠다(우회하지 않았다). 제3자가 올린 텍스트 변환본을 읽었다. 변환에서 표·각주가 빠졌을 가능성을 배제하지 못한다. DeepMind 가 Gumbel 실험에 쓴 실제 학습률은 확인하지 못했다.
- AlphaZero 의 Science 게재본과 보충 의사코드, AGZ 의 Nature 게재본은 읽지 않았다. AGZ 는 UCL 저장소의 저자본, AZ 는 arXiv 2017 과 DeepMind 사전 공개본이다. 바둑 시간표의 "0 스텝 뒤" 는 사전 공개본에 적힌 대로 옮겼다.
- AGZ 표는 PDF 를 텍스트로 뽑아 읽었다. 쪽 그림으로는 대조하지 못했다(렌더링 도구 없음).
- Oracle 블로그 [23] 는 본문을 읽지 못했다.
- AlphaZero 계열의 짧은 학습·작은 판에서 시간표를 비교한 자료는 철저히 찾지 않았다(검색 몇 번).
- LightZero 의 설정은 이름이 든 파일만 읽었다. 학습 진입점에서 문턱 값을 덮어쓰는지는 확인하지 않았다. MiniZero 의 코드 기본값이 논문 실험 때와 같았는지도 확인하지 않았다.
- mctx 는 파일 목록, README, 두 예제의 검색 결과만 봤다.
- 돌고 있는 study 의 기록(`optuna/`)과 체크포인트는 보지 않았다. 어느 학습률이 좋은지, 우리 실행에서 학습률 곡선·손실이 어떤지는 이 문서가 말하지 않는다.
- 작업자 프로세스가 실행 중의 코드 변경을 읽는다는 것은 Windows 의 spawn 방식에서 온 **추정**이고 시험하지 않았다.

## 읽은 방법

- **원문을 그대로 읽음** (필요한 절·구절을 검색해 해당 부분을 읽었고 전체 통독은 아니다):
  - PDF 를 `pdftotext` 로 뽑음: [1] [2] [3] [6] [7] [11] [12] [13] [22] [25] [26]. PDF 는 웹 읽기 도구가 세션의 임시 폴더에 저장한 것이다.
  - 파일·페이지를 `curl` 로 받아 화면에서 읽음: [4] [5] [8] [9] [10] [14] [15] [18] [19] [20] [21] [24], [27]·[28] 은 arXiv 초록만.
  - [17] 은 설치된 torch 2.15.0 의 파일이다.
- **요약 도구를 거쳐 읽음:** [16] (PyTorch 웹 문서. 본문 설명은 [17] 로 확인했다).
- **검색 결과의 요약만:** [23].

## 출처

1. Silver 외, *Mastering the game of Go without human knowledge*, 2017 (저자본). https://discovery.ucl.ac.uk/id/eprint/10045895/1/agz_unformatted_nature.pdf
2. Silver 외, *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, 2017. https://arxiv.org/pdf/1712.01815
3. Silver 외, AlphaZero (Science 2018) 사전 공개본. https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphazero-shedding-new-light-on-chess-shogi-and-go/alphazero_preprint.pdf
4. MuZero 의사코드 (논문의 부속 파일). https://arxiv.org/src/1911.08265v2/anc/pseudocode.py
5. Danihelka 외, *Policy improvement by planning with Gumbel*, ICLR 2022. 원본 https://openreview.net/forum?id=bERaNdoegnO , 읽은 변환본 https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt
6. Schrittwieser 외, *Online and Offline Reinforcement Learning by Planning with a Learned Model*, 2021. https://arxiv.org/pdf/2104.06294
7. Schrittwieser 외, *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*. https://arxiv.org/pdf/1911.08265
8. pgx AlphaZero 예제. https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/examples/alphazero/train.py , https://github.com/sotetsuk/pgx/blob/87278d2d6e677fd87248c457207b59cfa42e578d/examples/alphazero/README.md
9. LightZero. 아래 주소의 앞부분은 https://github.com/opendilab/LightZero/blob/003772de4da58df09f11866c383446a5a841f1b0/ 이다: `lzero/policy/gumbel_muzero.py`, `lzero/policy/gumbel_alphazero.py`, `zoo/board_games/gomoku/config/gomoku_gumbel_alphazero_bot_mode_config.py`, `zoo/board_games/gomoku/config/gomoku_gumbel_muzero_bot_mode_config.py`, `zoo/board_games/tictactoe/config/tictactoe_gumbel_muzero_bot_mode_config.py`, `lzero/agent/config/gumbel_muzero/tictactoe_play_with_bot.py`, `zoo/atari/config/atari_gumbel_muzero_config.py`
10. MiniZero 코드. https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/config/configuration.cpp , https://github.com/rlglab/minizero/blob/06bcbef9e85936e47e2d2df3efa172cae2d2b4fd/minizero/learner/train.py
11. *MiniZero: Comparative Analysis of AlphaZero and MuZero on Go, Othello, and Atari Games*. https://arxiv.org/pdf/2310.11305
12. Tian 외, *ELF OpenGo*, 2019. https://arxiv.org/pdf/1902.04522
13. Wu, *Accelerating Self-Play Learning in Go* (KataGo). https://arxiv.org/pdf/1902.10565
14. KataGo `train.py`. https://github.com/lightvector/KataGo/blob/863fd1318a83d514427f8c0dd5ec25f87bd1180a/python/train.py , https://github.com/lightvector/KataGo/blob/863fd1318a83d514427f8c0dd5ec25f87bd1180a/SelfplayTraining.md
15. OpenSpiel AlphaZero. 앞부분 https://github.com/google-deepmind/open_spiel/blob/4956843d7375e29a4c986425c66f897d7ac15340/ : `open_spiel/python/examples/alpha_zero.py`, `open_spiel/python/algorithms/alpha_zero/model_nnx.py`, `open_spiel/algorithms/alpha_zero_torch/vpnet.cc`
16. PyTorch 문서, `torch.optim` (2.15). https://docs.pytorch.org/docs/2.15/optim.html
17. PyTorch 2.15.0, `torch/optim/lr_scheduler.py`, `torch/optim/optimizer.py` (설치본). https://github.com/pytorch/pytorch/blob/d0f2af8b66b20da4baa50644c0cd3f887a2eae2e/torch/optim/lr_scheduler.py
18. mctx. https://github.com/google-deepmind/mctx/tree/428bfb7e1c931715cd3d74f9c65e9991afd86df8
19. ELF `start_server.sh`. https://github.com/pytorch/ELF/blob/e851e786ced8d26cf470f08a6b9bf7e413fc63f7/scripts/elfgames/go/start_server.sh
20. Minigo. 앞부분 https://github.com/tensorflow/minigo/blob/6d89c202cdceaf449aefc3149ab2110d44f1a6a4/ : `dual_net.py`, `ml_perf/flags/9/train.flags`, `ml_perf/flags/19/train.flags`
21. alpha-zero-general. https://github.com/suragnair/alpha-zero-general/blob/f1a78e0505c614205f8c60eaa82cd644a07a84b3/othello/pytorch/NNet.py
22. Wang 외, *Analysis of Hyper-Parameters for Small Games*, 2020. https://arxiv.org/pdf/2003.05988
23. Oracle Developers, *Lessons from AlphaZero (part 6): Hyperparameter tuning*. https://medium.com/oracledevs/lessons-from-alpha-zero-part-6-hyperparameter-tuning-b1cfcbe4ca9a
24. KataGo `TrainingHistory.md`. https://github.com/lightvector/KataGo/blob/863fd1318a83d514427f8c0dd5ec25f87bd1180a/TrainingHistory.md
25. Lyle 외, *Normalization and effective learning rates in reinforcement learning*, 2024. https://arxiv.org/pdf/2407.01800
26. Loshchilov, Hutter, *Decoupled Weight Decay Regularization*, ICLR 2019. https://arxiv.org/pdf/1711.05101
27. van Laarhoven, *L2 Regularization versus Batch and Weight Normalization*, 2017. https://arxiv.org/abs/1706.05350
28. Defazio 외, *The Road Less Scheduled*, 2024. https://arxiv.org/abs/2405.15682
