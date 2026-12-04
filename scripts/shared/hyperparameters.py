"""게임별 하이퍼파라미터. 처음 값이고, 바꾸면 기록한다.

Dirichlet alpha 는 10 / 평균 합법수다. 평균 합법수는 랜덤 AI 둘의 1만 판(시드 0~9999)에서 각 수의
합법수 개수를 더해 둔 수의 개수로 나눈 값이고, 2026-11-27 에 쟀다.

## 바꾼 기록

2026-11-27, 틱택토 (티켓 07). 처음 값은 temperature 1 인 첫 2수, 블록 2·채널 32, 세대마다 50판,
버퍼 5세대였고, 20세대 학습 뒤 후수 100판 중 14~22판을 졌다(시드 0~2). 지금 값(첫 9수 = 모든 수,
채널 64, 100판, 버퍼 10세대, 50세대)은 학습 시드 0~9 가 45·50세대에서 모두 선수·후수 무패였다
(Windows CPU, torch 스레드 1). 시드와 설정 비교는 저장소에 남기지 않은 일회성 스크립트로 쟀다.

2026-11-29, 나노 군의. 처음 값(200판, 버퍼 10세대, 스텝 200, lr 1e-3, c_puct 1.25, 첫 4수,
epsilon 0.25, alpha 1.09)을 Optuna 시도 t056 으로 바꿨다. 시험 판으로는 아직 재지 않았다.

- 첫 9수: 처음 설정의 후수 패배 국면에서 신경망이 지는 수를 비기는 수로 보고 있었다. 모든 수를
  temperature 1 로 두자 가치 일치율이 0.5 안팎에서 0.76 으로 올랐다. 드문 국면을 겪지 못한 것이
  원인이라는 것은 추정이다.
- 채널 64, 100판, 버퍼 10세대: 첫 9수만 바꾸고 50판을 두면 시드 0~2 에서 후수 패배가 남았다.
  판 수를 늘리면 시드 0~2 중 둘이, 채널까지 늘리면 셋 다 45세대부터 무패였다. 항목 하나씩의
  효과를 모두 가른 것은 아니다.

2026-11-27, 나노 군의 (티켓 09). 세대마다의 자가 대국을 100판에서 200판으로 늘렸다. 100판의 1차
학습은 시험 판 149/200 이었고, 100세대의 학습 샘플이 약 26,500개뿐이라 데이터 부족으로
추정했다 (`docs/nano-verification-report.md`). 200판의 결과는 아직 없다. 체크포인트는 5세대마다
남긴다 (1차는 세대마다). 학습의 결과에는 영향이 없다.

2026-11-28, 나노 군의의 시작 배치를 바꿨다 (ADR-0007). 새 배치의 평균 합법수에 맞춰 Dirichlet
alpha 를 1.08 에서 1.09 로 고쳤다. 위의 기록과 그때까지의 성적은 이전 배치의 것이다.

2026-11-28, 군의의 자가 대국을 64판씩 함께 두며 신경망 평가를 묶는다 (`parallel_games`). 탐색과
학습의 방식은 같다. 틱택토는 한 판씩이다.

2026-11-28, 군의의 자가 대국에서 평가한 판의 답을 세대 안에서 기억하고(`evaluation_cache`, 나노
10만·미니 5만 판), CUDA 에서는 평가를 기록해 재생한다(`cuda_graph`). 방식은 같고,
부동소수점 끝자리의
차이로 드물게 수가 달라질 수 있다.

2026-11-29, 군의의 자가 대국을 작업자 프로세스에 나눠 둔다 (`self_play_workers`, 나노 8·미니 4,
`docs/speedup.md`). 대국마다의 시드와 시작 국면은 그대로이고, 작업자마다 묶는 크기와 답 기억이
따로라 GPU 에서 부동소수점 끝자리부터 갈릴 수 있다. 평가는 CUDA 그대로다 — CPU 는 어느 작업자
수에서도 느렸다.

2026-11-29, 탐색 방식 Gumbel 을 더했다 (ADR-0009, `GUMBEL`). 아래 게임마다의 자가 대국 설정은
모두 PUCT 이고 값은 그대로다. Gumbel 로 고르면(`scripts.shared.setups.with_method`) 탐색 횟수만
남기고 루트 노이즈와 temperature 수를 뺀다.

2026-11-30, 미니 군의의 배치에 兵 하나를 더했다 (ADR-0011). 새 배치의 측정으로 Dirichlet alpha 를
0.69 → 0.68(10 / 14.73), temperature 수를 10 → 11(랜덤 대국 길이 중앙값 34 의 3분의 1)로
고쳤다. 같은 규칙으로 다시 계산했을 뿐이고 학습으로 고른 값이 아니다.

2026-11-29, 틱택토 Gumbel 검증 (`TICTACTOE_GUMBEL_INITIAL_START_FRACTION`). PUCT 와 같이 초기
국면에서만 시작하면 학습 시드 0·1·2 의 후수 패배가 4·27·0판, 가치 일치율이 0.28·0.28·0.31 이었다.
마지막 세대 자가 대국은 96~100판이 무승부였다. temperature 가 없어 드문 국면을 겪지 못한 것으로
보았고, 나노처럼 75% 를 도달 가능한 국면에서 시작하자 세 시드 모두 무패, 일치율 0.86~0.91 이었다
(Windows CPU, torch 스레드 1, 일회성 스크립트). 탐색과 다른 값은 그대로다. PUCT 틱택토는 바꾸지
않았다.

2026-12-02, 미니 군의 (5단계, 티켓 03). 처음 값(탐색 100, 판 100, 버퍼 10, 스텝 200, lr 1e-3, Gumbel
c_scale 0.1, 초기 국면 시작 비율 0.25)을 하루 학습의 설정 B 로 바꿨다. 탐색 40, 판 200, 버퍼 40,
스텝 250, lr 0.0025, c_scale 0.4(`MINI_GUNGI_GUMBEL_C_SCALE`), 시작 비율 0.24 이고 신경망은 4x64
그대로다. 미니 Optuna(`optuna/mini.journal`, 상위 t030·t045·t025)의 상위 값 근처에서 소유자가
두 설정 A·B 를 골라 함께 학습했고(상위 3개를 시드 1 로 다시 돌리는 단계는 건너뛰었다), 멈춘 세대
(A 690, B 1020)의 연습 시작 판 패널 점수가 459.0 대 460.0 이라 규칙대로 B 다. 둘의 Elo 차이는
+7(95% 구간 -17~+28)로 가를 수 없다 (`docs/mini-training-report.md`). 값은 Gumbel 로 골랐고
PUCT 의 미니 자가 대국도 같은 탐색 횟수·학습 값을 쓰지만 PUCT 로는 재지 않았다. 하루 학습은
두 설정을 함께 돌려 자가 대국 작업자를 2 로 줄였고, 여기 값(4)은 그대로다. 이 날짜 전의 미니
속도 측정(`scripts.benchmark`, `docs/speedup.md`)은 탐색 100·판 100 의 값이라 그 뒤와 비교하지
않는다.

2026-12-03, 미들 군의의 처음 값을 더했다 (7단계, 티켓 02). 신경망 10x128 은 소유자가 정했고, 자가
대국과 학습의 값은 미니의 것을 옮겼다. 학습으로 고른 값이 아니고 티켓 04 의 Optuna 에서 고른다.
"""

from dataclasses import replace

from ai.gumbel import GumbelConfig
from ai.mcts import RootNoise
from ai.resnet import ResNetConfig
from ai.self_play import SelfPlayConfig
from ai.training import TrainingConfig

# Gumbel 탐색 방식의 고유 값 (ADR-0009). mctx `gumbel_muzero_policy` 의 기본값이다. 미니 군의의
# 자가 대국만 c_scale 을 바꾼다(`MINI_GUNGI_GUMBEL_C_SCALE`, ADR-0010). 평가의 값은 바꾸지 않는다.
# 게임마다 같다. Gumbel 로 고르면 자가 대국은 이 값으로, 평가는 노이즈를 끈 `EVALUATION_GUMBEL`
# 로 둔다. 탐색 횟수와 c_puct 밖의 PUCT 고유 값(루트 노이즈, temperature 수)은 쓰지 않는다.
GUMBEL = GumbelConfig(considered=16, c_visit=50.0, c_scale=0.1, gumbel_scale=1.0)
EVALUATION_GUMBEL = replace(GUMBEL, gumbel_scale=0.0)

TICTACTOE_SELF_PLAY = SelfPlayConfig(
    simulations=50,
    # 평균 합법수 5.569 = 425,793 / 76,451 수 (일회성 스크립트).
    root_noise=RootNoise(alpha=1.80, epsilon=0.25),
    # 틱택토의 가장 긴 대국이라 모든 수를 temperature 1 로 고른다.
    exploration_moves=9,
)

# Optuna 시도 t056 (아래 `NANO_GUNGI_TRAINING` 의 주석). 처음 alpha 1.09 는 10 / 평균 합법수
# 9.206 이었다.
NANO_GUNGI_SELF_PLAY = SelfPlayConfig(
    simulations=100,
    root_noise=RootNoise(alpha=0.95, epsilon=0.237),
    exploration_moves=2,
    c_puct=1.4,
)

# 구조와 학습 양은 spec 에 없는 값이다. 틱택토는 07 에서 골랐고, 나노는 처음 값이라 나노 검증(09)
# 에서 다시 본다.
TICTACTOE_NETWORK = ResNetConfig(blocks=2, channels=64)
TICTACTOE_TRAINING = TrainingConfig(
    self_play=TICTACTOE_SELF_PLAY,
    episodes_per_generation=100,
    buffer_generations=10,
    steps_per_generation=100,
    batch_size=64,
)
# 틱택토 검증(`scripts.verify_tictactoe`)이 학습하는 세대 수.
TICTACTOE_GENERATIONS = 50
# 평가 대국의 탐색 횟수와 temperature.
TICTACTOE_EVALUATION_SIMULATIONS = 50
TICTACTOE_EVALUATION_TEMPERATURE = 0.0
# Gumbel 로 학습할 때 자가 대국 가운데 초기 국면에서 시작하는 판의 비율. 나머지는 도달 가능하고
# 끝나지 않은 상태에서 균등하게 뽑는다. PUCT 는 첫 9수 temperature 가 그 탐험을 맡아 1 이다.
TICTACTOE_GUMBEL_INITIAL_START_FRACTION = 0.25

# 자가 대국 가운데 시작 국면에서 시작하는 판의 비율. 나머지는 도달 가능하고 끝나지 않은 상태에서
# 균등하게 뽑는다 (ADR-0007).
NANO_GUNGI_INITIAL_START_FRACTION = 0.25
# 나노 검증(`scripts.verify_nano`)이 학습하는 세대 수.
NANO_GUNGI_GENERATIONS = 100
# 평가 대국의 탐색 횟수와 temperature (ADR-0007). 2026-11-29 에 100 에서 800 으로 올렸다.
# 튜닝(`scripts.optimize`·`tune`)의 연습용 판 채점도 이 값을 쓴다.
NANO_GUNGI_EVALUATION_SIMULATIONS = 800
NANO_GUNGI_EVALUATION_TEMPERATURE = 0.0
# 최선수 비율 진단이 보는 국면 수와 뽑는 시드.
NANO_GUNGI_BEST_MOVE_SAMPLE = 5000
NANO_GUNGI_BEST_MOVE_SEED = 0

# 아래의 실력 측정(`scripts.grade`·`rate`·`make_levels`)은 모든 게임이 함께 쓴다.
# 시험 판 채점(`scripts.grade`·`tune`)에서 함께 두는 판 수와 답을 기억하는 판 수의 상한.
GRADE_PARALLEL_TRIALS = 64
GRADE_EVALUATION_CACHE = 200_000
# 평가 AI 의 temperature. 탐색 횟수는 게임마다의 평가 값을 쓴다.
EVALUATION_TEMPERATURE = 0.0
# 풀이가 없는 게임의 시작 판: 초기 국면에서 무작위로 두는 수의 범위, 이 깊이 안에 승패가
# 강제되는 판은 버린다, 시드.
OPENING_PLIES = (2, 8)
OPENING_DEPTH = 3
OPENING_SEED = 0

# 세대마다의 Elo(`scripts.rate`). 대진마다의 시작 판 수(선후를 바꿔 두 판씩).
ELO_OPENINGS = 50
# 서로 두는 체크포인트의 저장 순번 차이.
ELO_GAPS = (1, 5, 20)
# 랜덤 AI 와는 1·2·5번째, 이 간격의 순번, 마지막 체크포인트가 둔다.
ELO_ANCHORED_EVERY = 10
# 대진마다 더하는 가상의 무승부 수.
ELO_PRIOR_DRAWS = 1.0

# 대국 화면의 난이도 단계(`scripts.make_levels`). 맨 위 단계는 완벽한 상대(풀이가 있는 게임),
# 없으면 가장 강한 세대다. 그 아래 단계의 목표 점수와 허용 오차. 맨 위보다 `LEVEL_TOP_MARGIN`
# 이상 낮게 깎는다. `LEVEL_TARGETS` 는 나노 군의의 목표다(2026-11-29).
LEVEL_TARGETS = (600.0, 700.0, 800.0, 900.0)
# 나노 밖의 게임은 `LEVEL_FIRST_TARGET` 부터 `LEVEL_TARGET_STEP` 간격이고, 마지막 목표와 맨 위
# 사이가 간격의 1.5배보다 크면 하나 더 더한다(`scripts.shared.levels.stepped_targets`). 미니의
# 맨 위는 Elo 약 1610 이라 간격 100 이면 단계가 열 개를 넘는다 — 소유자가 200 으로 정했다
# (2026-12-02, `.scratch/mini-training/issues/04`).
LEVEL_FIXED_TARGETS = {"nano-gungi": LEVEL_TARGETS}
LEVEL_FIRST_TARGET = 600.0
LEVEL_TARGET_STEP = 200.0
LEVEL_TOLERANCE = 20.0
LEVEL_TOP_MARGIN = 20.0
# 아래 단계는 기반 세대를 `LEVEL_BASE_SIMULATIONS` 번 탐색하게 하고, 어떤 확률로 1위 수 대신
# 방문 수 2위부터 `1 + 후보 수` 위까지의 수를 두게 해 약하게 한다. 방문 비율이 문턱보다 적은 수는
# 두지 않는다. 나노 군의에서 32번 탐색은 완벽한 상대와 거의 비긴다(2026-11-29).
LEVEL_BASE_SIMULATIONS = 32
# `(후보 수, 방문 비율 문턱)`. 앞의 것이 그럴듯하게 진다. 좁은 것(2·3위)은 늘 두어도 맨 위보다
# 약 90점만 낮아(2026-11-29) 더 낮은 목표는 넓은 것으로 맞춘다.
LEVEL_WIDTHS = ((2, 0.1), (4, 0.03))
# 기반 세대: 점수가 가장 높은 세대와 이 저장 순번의 이른 세대. 앞의 것을 먼저 쓴다.
LEVEL_BASES = (1,)
# 처음 재 보는 확률. 목표 점수에 오차 안으로 맞지 않으면 사이를 어림해 몇 번 더 잰다.
LEVEL_PROBABILITIES = (0.25, 0.5, 0.75, 1.0)
LEVEL_REFINE_ROUNDS = 4
# 맨 위 단계의 점수를 재는 상대의 저장 순번. 랜덤 AI 와 가장 강한 세대도 함께 둔다.
LEVEL_OPPONENTS = (1, 5)
# 대국 화면의 AI 추천수와 형세(`scripts.shared.levels.advisor`)의 탐색 횟수와, 화면에 중간 결과를
# 보내는 간격. 트리 하나를 키우며 간격마다 보여 처음에는 대충, 갈수록 정확하다. 국면이 바뀌면 다음
# 간격에서 멈춘다(소유자 요청, 2026-12-02).
ADVICE_SIMULATIONS = 1600
ADVICE_EVERY = 20
# 추천하기 전에, 둔 뒤 상대가 이 수 안에 강제로 이기는 수를 추천에서 뺀다. 모두 그런 수면 바로 다음
# 수에 지는 수만 뺀다. 화면에 보이는 개수만큼 안전한 수를 찾으면 그만 확인한다. 1600번
# 탐색이 이런 수를 1순위로 추천한 적이 있다(소유자가 발견, 2026-12-03).
ADVICE_FORCED_DEPTH = 3
ADVICE_SAFE_MOVES = 3

NANO_GUNGI_NETWORK = ResNetConfig(blocks=4, channels=64)
# 자가 대국과 학습의 값은 Optuna study `nano-optuna`(`scripts.optimize`, 계산량 4M, 학습 시드 0)의
# 시도 t056 이다. 연습용 판 191/200 으로 공동 2위였고, 상위권 범위의 가운데라 골랐다. 시드 하나라
# 상위권 사이의 1~3판 차이는 잡음일 수 있다. 400판 x 100회 x 100세대(`NANO_GUNGI_GENERATIONS`)가
# study 의 계산량과 같다.
NANO_GUNGI_TRAINING = TrainingConfig(
    self_play=NANO_GUNGI_SELF_PLAY,
    episodes_per_generation=400,
    buffer_generations=39,
    steps_per_generation=114,
    batch_size=128,
    learning_rate=1e-3,
    checkpoint_every=5,
    parallel_games=64,
    evaluation_cache=100_000,
    cuda_graph=True,
    # 1·2·4·8·12 에서 8 이 가장 빨랐다 (5.42 → 1.59초/세대).
    self_play_workers=8,
)

# 미니 군의. 자가 대국과 학습의 값은 5단계 하루 학습의 설정 B 다(위의 2026-12-02 기록). Gumbel 로
# 골랐다. 루트 노이즈와 temperature 수는 PUCT 의 값이라 고르지 않았다.
MINI_GUNGI_SELF_PLAY = SelfPlayConfig(
    simulations=40,
    # 평균 합법수 14.73. 측정 보고(`docs/measurement-report.md`)의 평균 분기 계수 (ADR-0011 배치).
    root_noise=RootNoise(alpha=0.68, epsilon=0.25),
    # 랜덤 대국 길이의 중앙값 34수의 3분의 1.
    exploration_moves=11,
)
MINI_GUNGI_NETWORK = ResNetConfig(blocks=4, channels=64)
MINI_GUNGI_TRAINING = TrainingConfig(
    self_play=MINI_GUNGI_SELF_PLAY,
    episodes_per_generation=200,
    buffer_generations=40,
    steps_per_generation=250,
    batch_size=128,
    learning_rate=0.0025,
    checkpoint_every=5,
    parallel_games=64,
    evaluation_cache=50_000,
    cuda_graph=True,
    # 학습하지 않은 신경망으로 4 에서 더 빨라지지 않았다 (17.8 → 13.9초/세대). 200수까지 가는
    # 대국 한 판이 세대 시간의 바닥이다. 학습한 신경망의 대국 길이로 5단계에서 다시 잰다.
    self_play_workers=4,
    # 6단계의 학습 방법 M1~M7 은 군의 학습에서 항상 켠다 (소유자 결정, 2026-12-04). 값은 각 방법의
    # 첫 값이고 Elo 로 고른 것이 아니다 (`.scratch/training-methods/issues/01`). M5 는 Gumbel 에서만
    # 켤 수 있어 `scripts.shared.setups.with_method` 가 켠다. M8(신경망)은 게임의 신경망 설정이다.
    # M6 은 100세대에 걸쳐 내린다. 더 길게 학습하면 `--learning-rate-decay-generations` 로 늘린다.
    soft_policy_weight=8.0,
    opponent_policy_weight=0.15,
    short_value_weight=0.6,
    short_value_horizons=(3.0, 10.0),
    value_mix=0.25,
    learning_rate_decay_generations=100,
    learning_rate_final_fraction=0.1,
    weight_average_decay=0.999,
    # 자가 대국 평가와 학습 스텝을 bf16 으로 한다(CUDA 에서만, 소유자 결정 2026-12-04, ADR-0008 의
    # 고침). 미들이 이어받는다. 미니에서는 속도를 재지 않았다.
    precision="bf16",
)
# M5 의 첫 값 (KataGo). Gumbel 자가 대국에만 켠다.
GUMBEL_SURPRISE_FRACTION = 0.5
MINI_GUNGI_EVALUATION_SIMULATIONS = 100
# Gumbel 로 학습할 때의 자가 대국 시작 (ADR-0010, 틱택토의 교훈). 24% 는 초기 국면, 나머지는 초기
# 국면에서 0~8수를 무작위로 둔 판이다. 시험 시작 판과 `board_key` 가 같거나 끝난 판은 다시 뽑는다.
# PUCT 는 초기 국면에서만 시작한다 — 노이즈와 temperature 가 탐험을 맡는다.
MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION = 0.24
MINI_GUNGI_GUMBEL_START_PLIES = (0, 8)
# Gumbel 로 학습할 때 자가 대국의 Q 배율(`GUMBEL.c_scale` 을 바꾼다). 평가(`EVALUATION_GUMBEL`)는
# 그대로다.
MINI_GUNGI_GUMBEL_C_SCALE = 0.4

# 미들 군의. 신경망 크기는 소유자가 정했고(스펙), 나머지는 미니에서 옮긴 처음 값이다. Gumbel 로
# 학습한다 (스펙). 루트 노이즈와 temperature 수는 PUCT 로 바꿀 때만 쓴다.
MIDDLE_GUNGI_SELF_PLAY = SelfPlayConfig(
    simulations=40,
    # 랜덤 AI 끼리의 평균 합법수 43.8 (스펙의 "측정"). 10 / 43.8 이다.
    root_noise=RootNoise(alpha=0.23, epsilon=0.25),
    # 랜덤 대국 길이의 중앙값 89수의 3분의 1.
    exploration_moves=30,
)
# 정책 출력의 모양은 티켓 04 에서 40세대씩 짧게 학습해 골랐다: `products` 254.5 점,
# `planes` 188.0 점 (ADR-0013 7절).
MIDDLE_GUNGI_NETWORK = ResNetConfig(blocks=10, channels=128, policy_head="products")
MIDDLE_GUNGI_TRAINING = replace(
    MINI_GUNGI_TRAINING,
    self_play=MIDDLE_GUNGI_SELF_PLAY,
    # 소유자 결정(2026-12-04): 256 으로 고정한다. 미니는 128 이고 AlphaZero 계열은 256~4096 이다.
    # Optuna 로 고르지 않는다 (티켓 04).
    batch_size=256,
    # 답 하나가 28.7KB 다(미니 7.1KB). 64판을 함께 둘 때 다시 쓰는 비율은 5,000개부터 늘지 않았다
    # (2세대 신경망에서 9.5%). 두 배로 잡아 작업자 하나에 약 290MB 다.
    evaluation_cache=10_000,
    # 작업자 프로세스 없이 학습하는 프로세스에서 둔다. Rust 자가 대국에서 작업자 1·2·3 을 재 보니 1 이
    # 가장 빨랐다(64판, fp32 21.9·25.9·32.5초, bf16 12.4·14.7초). 작업자가 늘면 GPU 를 나눠 써 평가를
    # 묶는 크기가 줄어든다 (`.scratch/training-speed`, 2026-12-04).
    self_play_workers=1,
    # 자가 대국 평가와 학습 스텝을 bf16 으로 한다(CUDA 에서만, 소유자 결정 2026-12-04, ADR-0008 의
    # 고침). fp32 와의 학습 비교(`.scratch/training-speed/issues/02-bf16.md` 5)는 아직 하지 않았다.
    precision="bf16",
)
MIDDLE_GUNGI_EVALUATION_SIMULATIONS = 100
# Gumbel 로 학습할 때의 자가 대국 시작과 Q 배율. 미니에서 옮긴 처음 값이다.
MIDDLE_GUNGI_GUMBEL_INITIAL_START_FRACTION = MINI_GUNGI_GUMBEL_INITIAL_START_FRACTION
MIDDLE_GUNGI_GUMBEL_START_PLIES = MINI_GUNGI_GUMBEL_START_PLIES
MIDDLE_GUNGI_GUMBEL_C_SCALE = MINI_GUNGI_GUMBEL_C_SCALE
