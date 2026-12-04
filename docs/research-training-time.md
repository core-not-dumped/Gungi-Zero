# 학습의 벽시계 시간을 더 줄이는 방법 (조사, 2026-12-04)

대상은 지금 학습하는 **미들 군의(7×7, 10x128, `products` 머리, Gumbel, Rust 자가 대국)** 이고, 미니에도 쓸 수 있는 것은 함께 적는다. "빨리" 는 같은 강함에 닿는 벽시계 시간이고, 두 축으로 본다 — **(A) 한 세대의 계산 시간**(처리량)과 **(B) 같은 Elo 에 필요한 세대·자가 대국의 양**(표본 효율). 코드는 바꾸지 않았고 학습·벤치마크도 돌리지 않았다. 저장소에 새로 만든 파일은 이 문서뿐이다.

표시는 앞선 조사와 같다: **[자료]** 는 아래 출처에서 읽어 확인한 것, **[저장소]** 는 이 저장소의 코드·문서·기록에서 확인한 것, **[계산]** 은 이 문서의 산수, **[추정]** 은 확인하지 않은 판단이다. 출처 번호는 [끝의 목록](#출처)이다. ADR-0008 의 구분도 그대로 쓴다 — **가** 는 두는 수를 바꾸지 않는 속도 개선(같은 수 테스트로 확인), **나** 는 학습 동작이 바뀌어 같은 계산량에서 점수로 비교해야 하는 변경이다.

## 앞선 조사(`docs/research-faster-training.md`, 2026-12-01)와 무엇이 다른가

앞선 조사는 **Python 엔진의 미니**를 대상으로 썼고, 그 뒤로 상황이 크게 바뀌었다. 이 문서는 그 문서를 대신하지 않고 이어 쓴다. 거기서 다룬 일반론(KataGo Table 2 의 배수, progressive simulation, Reanalyse, EfficientZero 를 뺀 이유, 9×9 의 판 크기 문제)은 되풀이하지 않는다.

| 앞선 조사의 권고 | 지금 상태 **[저장소]** |
| --- | --- |
| CUDA graph 를 묶음 크기 몇 단계로 | **했다.** 8·16·32·64 판 기록, 미니 4x64 −18%·6x96 −29% (`docs/speedup.md` 티켓 04) |
| 보조 정책 타깃 2개, 짧은 시야 가치, surprise weighting | **구현했다** (M1·M2·M3·M5, 티켓 01). 미들 Optuna 에서는 **꺼져 있다** (아래 B1) |
| progressive simulation, Gumbel 첫 k수 섞기, playout cap | M10·M11·M12 로 구현했다가 **지웠다** (티켓 02 의 Comments). 다시 권하지 않는다 |
| Rust 엔진 | **했다.** 미니 자가 대국 13.9배(작업자 1), 미들 4.1배 (ADR-0012) |
| AMP(bf16)·학습과 자가 대국 겹치기·TensorRT 는 뺀다 | 뺀 이유가 "신경망·학습의 몫이 작다" 였다. **Rust 뒤 그 전제가 뒤집혔다** — 이 문서의 A 절이 다시 본다 |

바뀐 핵심은 하나다. **[저장소]** Rust 로 옮긴 뒤 자가 대국 시간의 대부분이 신경망이다. 미니 6x96 은 자가 대국의 90%, 4x64 는 81% 가 신경망이었고(`docs/speedup.md` 티켓 04 의 1절), 미들(판 100·탐색 100·작업자 2·스텝 200)의 세대는 자가 대국 31.0초(82%) + 학습 7.0초(18%)이며 병목은 자가 대국의 신경망 평가다(평균 묶음 21.6, GPU 사용률 평균 79%, 50% 미만인 시간 20%, ADR-0013 §9). 이제 줄일 곳은 **GPU 계산과 GPU 가 노는 시간**, 그리고 **세대 수** 다.

## 요약

1. **(이 조사 뒤 반영됨: `8bb5f70` 에서 M1~M7 이 군의의 기본값이 되었다. 실행 계획은 `.scratch/training-speed/spec.md`.)** **(B, 코드 없음) 미들에서 M1·M2·M3·M5 를 켠다.** 미니에서 M1~M7 을 켠 C 는 100세대에 B 1020세대 대비 −38, 꺼진 B 는 −84 였고 B 가 200세대에 닿은 수준(−30)을 C 는 100세대 근처에서 넘었다 — 초반 약 2배 **[저장소, 시드 하나, 구간 ±15~25]**. 미들 Optuna 는 이 중 M7 만 고른다. 가장 싸고 효과가 클 것 같은 항목이다 **[추정]**.
2. **(A, 나) 자가 대국 신경망을 낮은 정밀도로.** KataGo 는 GPU 의 계산 능력에 따라 FP16 을 자동으로 쓰고 TensorRT 를 "보통 가장 빠른" 백엔드로 꼽는다 [2][3]. 이 저장소에서는 학습 스텝에서만 bf16 1.54배·bf16 + `channels_last` 1.79배를 쟀다(ADR-0013 §9). 추론 쪽 배율은 재지 않았다. **두는 수가 바뀌고 ADR-0008 이 fp16 을 소유자 결정으로 뺐으므로 소유자가 정할 일이다.** 먼저 신경망 호출 하나의 시간만 잰다.
3. **(A, 나, 작은 코드) 학습을 bf16 + `channels_last` 로.** 잰 값(1.79배)으로 미들 세대의 학습 7.0 → 약 3.9초, 세대 약 8% **[계산]**. 학습 스텝을 많이 고르는 Optuna 시도에서 더 크다. 2 와 같은 "정밀도" 비교 한 번에 묶는다.
4. **(A, 가) 한 작업자 안에서 Rust 계산과 GPU 계산을 겹친다.** 지금은 Rust 가 묶음을 만들고 → GPU 가 평가하고 → Rust 가 잇는 일이 번갈아 돈다(`native/self_play.py`). GPU 가 쉬는 21% 가 상한이다 **[계산]**. 2 를 하면 GPU 몫이 줄어 이 항목의 값어치가 커진다. 그 전에 코드 없이 `--parallel 128` 과 작업자 수를 다시 잰다.
5. **(B, 나, 큰 코드) 작은 신경망으로 시작해 키운다.** KataGo 본 학습은 6x96 → 10x128 → 15x192 → 20x256 으로 키웠고, 다음 크기를 **같은 데이터로 함께 학습**해 손실이 따라잡으면 바꿨다 [1, §2·부록 C]. 6x96 의 질의 비용은 10x128 의 약 3분의 1 이다 **[계산]**. 신경망 크기는 소유자가 정했으므로(ADR-0013) 소유자가 정할 일이다.
6. **미루는 것:** 학습과 자가 대국을 비동기로 겹치기(AlphaZero 방식 [4], 상한이 학습 몫 18% 이고 GPU 를 나눠 쓴다), TensorRT(Windows 에서 Torch-TensorRT 는 Dynamo 만 [8], torch 2.15 와의 짝은 확인 못 함), `torch.compile`(Windows CUDA 는 공식 지원이 아니다 [7]).

## 1. 지금 미들의 한 세대

**[저장소]**

| 항목 | 값 | 출처 |
| --- | --- | --- |
| 신경망 | ResNet 10x128, `products` 정책 머리, 가치 머리는 1x1 합성곱 → 완전연결 | `ai/resnet.py`, `MIDDLE_GUNGI_NETWORK` |
| 자가 대국 | Rust, Gumbel, 작업자 프로세스마다 64판 동시, 답 기억 1만(적중 약 10%) | `native/self_play.py`, `MIDDLE_GUNGI_TRAINING` |
| 신경망 호출 | 작업자마다 CUDA graph(8·16·32·64판), `inference_mode`, fp32(합성곱은 TF32 일 수 있다 **[추정]**, `docs/speedup.md` 3단계) | `ai/graphed.py`, `ai/network.py` |
| 학습 | Adam, 배치 256, 세대마다 스텝 수만큼, fp32, 한 프로세스에서 자가 대국 뒤에 | `ai/training.py` `train_steps` |
| 세대(판 100·탐색 100·작업자 2·스텝 200) | 자가 대국 31.0초 + 학습 7.0초(스텝당 34.8ms 중 backward 21.4·forward 9.0ms) | ADR-0013 §9 |
| Optuna 시도 | 계산량 100만(판 × 탐색 × 세대), 학습 약 63분 + 채점 | ADR-0013 §8·10 |

- **[저장소]** 자가 대국의 한 바퀴는 `player.run()`(Rust, GIL 을 놓는다) → `player.batch(boards)` → `evaluate_boards`(GPU, 끝나면 `.cpu()` 로 기다린다) → `player.answer(...)` 다(`native/self_play.py` `play_games`). 한 작업자 안에서는 CPU 와 GPU 가 서로를 기다린다. 작업자 2개가 GPU 를 나눠 써서 겹침이 조금 생긴다.
- **[계산]** 학습은 세대의 18% 다. 자가 대국(82%) 안의 신경망 몫은 미들에서 재지 않았지만, 미니 6x96 이 90% 였고 10x128·7×7 은 호출마다 계산이 더 크므로 그 이상일 것이다 **[추정]**. 그러면 세대 시간의 약 75% 가 자가 대국의 신경망이다 **[계산, 0.82 × 0.9]**.

## 2. (A) 한 세대의 계산 시간

### A1. 자가 대국 신경망의 정밀도 낮추기 (bf16/fp16) — 나, 소유자 결정

- **[자료]** KataGo 의 설정 예시는 CUDA 백엔드의 FP16 을 "compute capability 에 따라 자동으로" 쓴다고 하고 [3, `cudaUseFP16`], README 는 CUDA 가 OpenCL 보다 앞서는 경우로 "FP16 과 tensor core 를 지원하는" NVIDIA GPU 를 든다 [2, "OpenCL vs CUDA vs TensorRT…"]. 즉 이 분야의 대표 구현은 자가 대국·대국 추론을 반정밀도로 한다. 배율 수치는 이 문서들에 없다.
- **[자료]** PyTorch 의 `torch.autocast` 는 CUDA 에서 `conv2d`·`linear`·`matmul` 을 낮은 정밀도로, `softmax`·`exp`·`log`·`sum`·`mse_loss` 등은 float32 로 돌린다 [5, "CUDA Ops that can autocast to float16/float32"]. fp16 학습은 `GradScaler` 와 함께 쓴다고 쓰고, bf16 에 필요한지는 CUDA 쪽에 명시하지 않는다 [5].
- **[자료]** `channels_last` 의 이득은 "Tensor Core 를 지원하는 NVIDIA 하드웨어" 의 반정밀도에서 가장 크다고 쓴다(ResNet-50 AMP 학습에서 22%) [6, "Performance Gains"]. **[저장소]** fp32 에서는 미니 6x96 의 8판 호출이 292 → 570µs 로 느려졌다(티켓 04 미리 잰 값). 즉 `channels_last` 는 반정밀도와 함께일 때만 볼 것이다.
- **[저장소]** 학습 스텝(배치 256)에서는 bf16 autocast 1.54배, bf16 + `channels_last` 1.79배였다(ADR-0013 §9). 자가 대국의 묶음은 평균 21.6판으로 작아, 같은 배율이 나온다는 보장은 없다 — 작은 묶음은 커널 실행 비용의 몫이 크다(티켓 04 에서 4x64 는 8판 228µs, 64판 446µs).
- **[계산]** 신경망 몫을 자가 대국의 90% 로 두면, 추론이 1.5배 빨라질 때 자가 대국 31.0 → 21.7초, 2배면 17.1초다. 세대(38초)로는 각각 −24%·−37% 다. 배율은 재 봐야 안다.
- **ADR-0008 과의 관계 [저장소]:** ADR-0008 은 fp16 을 "프로젝트 소유자가 쓰지 않기로 했다" 로 뺐다. bf16 은 이름이 없지만 같은 성격이다(출력이 1e-3~1e-2 쯤 달라져 두는 수가 바뀐다 — BatchNorm 합치기가 9e-3 차이로 GPU 에서 수를 바꾼 것과 같은 크기 **[추정]**). 그래서 **가** 가 아니라 **나** 이고, 소유자가 ADR-0008 을 고칠지 정해야 한다. 같은 수 테스트 대신 학습 비교(같은 계산량, 점수)가 필요하다.
- **[추정] bf16 과 fp16:** RTX 4060(Ada)은 둘 다 tensor core 로 돈다. 추론에서는 가수부가 긴 fp16 이 출력 차이가 작고, 학습에서는 지수 범위가 넓은 bf16 이 `GradScaler` 없이 안전하다. KataGo 가 추론에 쓰는 것은 FP16 이다 [3]. 추론 fp16·학습 bf16 으로 나누는 것도 선택지다.
- **비용:** 작다. `GraphedNetwork` 를 기록할 때 `torch.autocast` 안에서 기록하고 출력을 float32 로 돌려 Rust 에 넘긴다. Rust 쪽은 받는 배열이 그대로라 고칠 것이 없다(Python·Rust 중복 규칙에 걸리지 않는다) **[저장소 + 추정]**. 설정 항목 하나가 늘어 `config_hash` 와 이어 하기에 영향이 있다.
- **재는 법:** (1) 일회성 코드로 10x128·7×7 신경망 호출 한 번의 시간을 8·16·32·64판에서 fp32·bf16·fp16(± `channels_last`)으로 잰다 — 티켓 04 의 표와 같은 방식. (2) 넣으면 `scripts.benchmark --game middle-gungi --method gumbel --engine rust --workers 1 2 --middle-checkpoint <파일>` 의 앞뒤. (3) 학습 비교는 B1 과 같은 방식.

### A2. 학습 스텝을 bf16 + `channels_last` 로 — 나, 작은 코드

- **[저장소]** 잰 값이 있다: 1.54배(bf16), 1.79배(bf16 + `channels_last`) (ADR-0013 §9). 학습 7.0초가 약 3.9초가 되어 세대가 약 8% 준다 **[계산]**. Optuna 는 학습 스텝을 50~400 에서 고르므로 스텝이 많은 시도에서는 몫이 더 크다.
- **[자료]** 손실(`mse_loss`, `cross_entropy`, `log_softmax`)은 autocast 가 float32 로 돌린다 [5]. 손실 식을 고칠 필요는 없을 것이다 **[추정]**.
- 가중치 끝자리가 바뀌므로 **나** 다. A1 과 함께 "정밀도" 하나로 묶어 한 번에 비교하면 비교 학습을 아낀다 **[추정]**.
- 재는 법: `scripts.benchmark --game middle-gungi … --steps 200` 의 학습 시간, 그다음 학습 비교.

### A3. 한 작업자 안에서 CPU 와 GPU 를 겹치기 — 가, 중간 코드

- **[저장소]** GPU 사용률 평균 79%, 50% 미만인 시간이 20% 다(ADR-0013 §9). 지금 한 작업자의 바퀴는 동기식이라 Rust 가 도는 동안 그 작업자의 GPU 몫은 쉰다.
- **[자료]** KataGo 는 탐색 스레드 수가 성능에서 "가장 중요한" 값이고 2~3배 차이를 낼 수 있다고 하며 [2, "Tuning for Performance"], 합성곱 신경망은 장치마다 NN 서버 스레드를 여럿 두면 처리량이 오를 수 있다고 쓴다 [3, `numNNServerThreadsPerModel`]. 탐색(CPU)과 신경망(GPU)을 동시에 돌려 GPU 를 채우는 구조다.
- **안:** 작업자 하나의 판을 두 묶음(Rust `Player` 둘)으로 나눈다. 묶음 A 를 GPU 에 넣고 결과를 기다리지 않은 채(`non_blocking` 복사 + 고정 메모리 + CUDA event) 묶음 B 의 Rust 계산을 돌리고, 번갈아 간다 **[추정]**.
- **수가 바뀌는가:** 판마다의 탐색·노이즈는 그대로이고 바뀌는 것은 **묶음의 구성** 뿐이다. 이것은 `parallel_games`·작업자 수를 바꾸는 것과 같은 성격(부동소수점 끝자리)이고, 판마다 답이 정해진 시험용 신경망(`tests/test_batched.py` 의 `PerBoardNetwork`)으로 같은 수를 확인할 수 있다 **[저장소 + 추정]**. ADR-0008 의 "CPU 에서 같은 수" 는 묶음이 달라지므로 그대로는 못 쓴다 — 작업자 수를 바꿀 때와 같은 확인 방식을 쓴다.
- **[계산] 상한:** GPU 가 늘 차면 자가 대국은 31.0 × 0.79 ≈ 24.5초(−21%)다. 묶음이 반으로 나뉘면 호출당 판 수가 줄어 GPU 효율이 떨어지므로 실제는 이보다 작다 **[추정]**. A1 로 GPU 몫이 줄면 CPU 몫이 커져 이 항목의 상한이 오른다.
- **먼저 코드 없이 (가):** 작업자 2개도 같은 일을 프로세스로 한다. `scripts.benchmark --game middle-gungi --engine rust --workers 1 2 3 --parallel 64 128` 로 작업자 수와 동시 판 수의 조합을 다시 잰다. 미니에서는 Rust 에서 작업자 1 이 빨랐지만(묶음이 커서) 미들은 신경망이 커서 다를 수 있다 **[추정]**. 판 수가 작업자 × 64 보다 많은 시도(판 300, 작업자 2)에서는 `--parallel 128` 이 묶음을 키운다. 작업자 수·`parallel_games` 는 설정 해시에서 어떻게 다뤄지는지 확인하지 않았다.
- 비용: `native/self_play.py` 의 구동 루프와 `evaluate_boards` 의 비동기화. Rust 코드는 그대로일 것이다 **[추정]**. 고정 메모리와 비동기 복사는 PyTorch 의 일반 기능이고 이 조사에서 문서를 따로 읽지 않았다.

### A4. 학습과 자가 대국을 비동기로 겹치기 — 나, 미룬다

- **[자료]** AlphaZero 는 AlphaGo Zero 와 달리 "반복이 끝나기를 기다리지 않고 계속 갱신되는 신경망 하나" 를 썼다 [4, 본문 AlphaGo Zero 와의 차이]. KataGo 도 자가 대국 GPU 와 학습 GPU 를 따로 두고 동시에 돌렸다 [1, 부록 C].
- **[저장소]** ADR-0008 이 "데이터가 한 세대 늦은 신경망에서 나온다" 로 뺐다. 넣으면 학습 방법 변경이다.
- **[계산]** 상한은 학습 몫 18%(A2 뒤에는 약 11%)다. GPU 한 장을 자가 대국과 나눠 쓰고 자가 대국이 이미 GPU 에 묶여 있으므로 실제 이득은 더 작다 **[추정]**. 이어 하기·작업자 상태·재현성까지 바뀌어 비용이 크다. A1~A3 뒤에도 학습 몫이 크면 다시 본다.

### A5. TensorRT·ONNX Runtime — 미룬다

- **[자료]** KataGo README 는 TensorRT 가 최신 NVIDIA GPU 에서 "보통 가장 빠른 백엔드" 이고 시작이 훨씬 오래 걸린다고 쓴다 [2]. 배율 수치는 없다.
- **[자료: 검색 요약]** Torch-TensorRT 는 Windows GPU 를 "Dynamo 만" 지원한다고 표에 적혀 있다 [8]. 이 저장소의 torch 2.15 와 맞는 판이 있는지는 확인하지 못했다.
- **[추정]** 이득의 대부분은 반정밀도와 층 합치기에서 온다. 반정밀도는 A1 으로 먼저 얻는다. BatchNorm 합치기는 티켓 04 에서 흔들림 안이었다. A1 뒤에도 신경망이 대부분이면 그때 본다. 넣으면 판 수별 엔진 여러 개와 CUDA graph 를 대신하는 구조가 필요하다.

### A6. `torch.compile` — 미룬다

- **[자료]** PyTorch 의 Windows 안내서는 TorchInductor 를 CPU·XPU 에서 다룬다 [7]. Windows 의 CUDA 는 커뮤니티의 `triton-windows` 로만 돈다는 것이 검색 결과의 요약이다 [7, 검색 요약]. 공식 지원 문장은 찾지 못했다.
- **[저장소]** 호출 비용은 CUDA graph 가 덜었고 `torch.jit` 은 이득이 없었다(`docs/speedup.md`). 합치기(conv-BN)는 출력이 달라지고 이득이 흔들림 안이었다.

## 3. (B) 같은 Elo 에 필요한 세대 줄이기

### B1. 미들에서 M1·M2·M3·M5 켜기 — 나, 코드 없음

- **[저장소] 미니의 결과** (티켓 02 Comments, B 1020세대와 500판씩 둔 Elo 차이, 시드 0, 차이 하나의 95% 구간 ±15~25):

| 세대 | B (방법 없음) | C (M1~M7) |
| ---: | ---: | ---: |
| 100 | −84 | −38 |
| 200 | −30 | −8 |
| 300 | −19 | +1 |
| 400 | +1 | +5 |

- **[계산 + 추정]** C 는 100세대에 B 의 약 200세대 수준이었다 — 초반 약 2배다. 400세대에서는 둘이 같다. 미들 Optuna 의 시도는 계산량 100만(판 100·탐색 100 이면 100세대)이라 바로 이 "초반" 구간에서 점수를 매긴다.
- **[자료]** KataGo 는 보조 정책 타깃을 빼면 같은 Elo 에 1.30배 걸렸다 [1, Table 2]. 부드러운 정책·짧은 시야 가치·surprise weighting 은 수치 없이 효과를 쓴다(앞선 조사 3.2·3.4·3.5).
- **[저장소] 한계:** 시드 하나다. C 뒤에 M3~M5·M7 의 계산을 고쳤고(`459e537`, `METHODS_VERSION` 2), 고친 계산 + M9 끔은 돌리지 않았다. 미들 Optuna 는 M7 만 고르고 M4·M6 은 끝난 뒤 켜고 끄는 비교로 본다고 정했다(ADR-0013 §8). M1~M3·M5 에 대해서는 정한 것이 없다.
- **[추정]** 도는 Optuna 를 바꾸지 않는다(범위가 바뀌면 study 를 멈춘다). Optuna 가 고른 설정으로 M4·M6 비교를 할 때 **M1·M2·M3·M5 를 켠 것도 함께 비교**하면 비교 학습 한 묶음으로 끝난다. 보조 머리 3개가 학습 스텝을 조금 늘린다(재지 않았다).
- 재는 법: 같은 계산량·시드 2개, 연습 시작 판의 패널 점수(ADR-0013 §8 의 규칙처럼 **결과를 보기 전에 선택 규칙을 정한다**), 그다음 `scripts.rate`.

### B2. 작은 신경망으로 시작해 키우기 — 나, 큰 코드, 소유자 결정

- **[자료]** KataGo 는 Leela Zero 처럼 작은 신경망으로 시작해 크기를 키웠고, **다음 크기를 같은 데이터로 함께 학습해 평균 손실이 따라잡으면 바꿨다**. 19일 본 학습에서 (6, 96) → (10, 128) → (15, 192) → (20, 256) 을 약 0.75·1.75·7.5일에 바꿨다 [1, §2]. 다음 크기를 함께 학습할 때는 학습 GPU 를 하나 더 썼다 [1, 부록 C]. 크기별 표는 b6c96 이 0.75일·0.4M 판, b10c128 이 1.75일·1.0M 판까지다 [1, Table 6].
- **[자료]** KataGo 는 b 블록 c 채널 신경망의 질의 비용을 b·c² 에 비례로 본다 [1, §5.1]. **[계산]** 6·96² ≈ 5.5만, 10·128² ≈ 16.4만으로 6x96 이 약 3분의 1 이다. 7×7 의 머리 비용은 넣지 않은 값이다.
- **[자료]** Net2Net 은 함수를 보존하는 변환으로 넓고 깊은 신경망에 지식을 "즉시" 옮겨 큰 신경망의 학습을 빠르게 한다고 쓴다 [9, 초록만 읽음]. KataGo 방식(같은 데이터로 따로 학습)과는 다른 길이다.
- **[저장소] 이 저장소에서:** 신경망 크기(10x128)는 소유자가 정했다(ADR-0013). 리플레이 버퍼는 저장하지 않아 "같은 데이터로 따로 학습" 은 같은 학습 프로세스 안에서 두 신경망을 함께 학습하는 방식이어야 한다 **[추정]**. 세대마다 같은 배치로 큰 신경망도 한 번 더 학습하면 학습 시간이 늘고(지금 10x128 학습 7초), 자가 대국은 6x96 이라 싸진다. 체크포인트·이어 하기·채점(가중치에서 구조를 읽는다)은 지금 구조로 대부분 된다 **[추정]**. `products` 머리는 판 크기·채널에 묶이지 않아 6x96 에도 그대로 붙는다 **[저장소, ADR-0013 §4]**.
- **[추정] 효과:** 군의 자료는 없다. 미니에서 6x96(H8)과 4x64 의 비교가 있지만 반대 방향(큰 신경망이 나중에 강한가)이다. 미들의 초반 세대가 길면 값어치가 있다.

### B3. 리플레이 창을 학습 진행에 따라 키우기 — 나, 작은 코드, 낮은 우선

- **[자료]** KataGo 는 최근 N_window 개의 샘플에서 고르게 뽑고, N_window 를 25만 샘플에서 시작해 전체 샘플 수의 준선형 함수(지수 0.75)로 키웠다 [1, 부록 C].
- **[저장소]** 우리 버퍼는 세대 수로 고정이다(Optuna 가 10~100 세대에서 고름). 초반에는 랜덤에 가까운 신경망의 대국이 버퍼에 오래 남는다.
- **[추정]** 버퍼 크기는 Optuna 가 고르므로 따로 고칠 값어치가 작다. 버퍼가 큰 설정이 뽑혔을 때 초반 학습이 느리면 본다.

### 다시 권하지 않는 것

| 항목 | 이유 |
| --- | --- |
| progressive simulation, Gumbel 첫 k수 섞기, playout cap (M10~M12) | 미니에서 해 보고 지웠다 (티켓 02 Comments) |
| RGSC (M9) | 같은 곳 |
| forced playouts, Dirichlet 관련 | Gumbel 에 맞지 않는다 (앞선 조사, 스펙 Out of Scope) |
| global pooling | 10블록 3×3 합성곱의 수용 영역(40칸 넘게)이 7×7 판을 덮고 가치 머리가 완전연결이다 **[계산 + 추정]**. KataGo 의 1.60배 [1, Table 2] 는 19×19 의 값이다 |
| 기권·판정 종료 | 미들 대국은 평균 30~36수이고 모두 帥 잡기로 끝났다(ADR-0013 §6) — 미니의 200수 꼬리 문제가 없다 **[저장소]** |
| 미니 가중치를 미들로 옮기기 | 미니는 4x64·`flat` 머리, 미들은 10x128·`products` 머리라 몸통 크기도 머리도 다르다 **[저장소]**. 옮기려면 B2 와 같은 크기 변환이 먼저다 |

## 4. 권고

모두 **[추정]**(이 조사의 판단)이다. 도는 Optuna 가 끝날 때까지 코드를 바꾸지 않는다 — 작업자가 새로 뜰 때 바뀐 코드를 읽는다.

| 순위 | 항목 | 구분 | 비용 | 기대 (근거) | 재는 법 |
| ---: | --- | --- | --- | --- | --- |
| 1 | 미들에서 M1·M2·M3·M5 켜기 | 나 | 없음 | 미니 초반 약 2배 (B1, 시드 하나) | Optuna 뒤 M4·M6 비교에 함께 넣는다. 같은 계산량·시드 2개·연습 시작 판 패널 점수, 규칙을 먼저 정한다 |
| 2 | 자가 대국 추론 bf16/fp16 (+ `channels_last`) | 나, 소유자 결정 (ADR-0008) | 작음 | 세대 −24~−37% 가 1.5~2배 가정의 값 (A1) | 먼저 신경망 호출 하나를 8·16·32·64판에서 잰다(티켓 04 방식). 넣으면 `scripts.benchmark --game middle-gungi --method gumbel --engine rust --workers 1 2`, 그다음 학습 비교 |
| 3 | 학습 bf16 + `channels_last` | 나 | 작음 | 학습 스텝 1.79배 잰 값, 세대 약 −8% (A2) | `scripts.benchmark … --steps 200` 의 학습 시간. 학습 비교는 2 와 한 번에 |
| 4 | 작업자 수·동시 판 수 다시 재기, 그다음 작업자 안 CPU·GPU 겹치기 | 가 | 없음 → 중간 | GPU 가 쉬는 21% 가 상한 (A3) | `scripts.benchmark --game middle-gungi --engine rust --workers 1 2 3 --parallel 64 128`, 같은 수는 `PerBoardNetwork` 테스트, `nvidia-smi` 사용률 |
| 5 | 6x96 으로 시작해 10x128 로 키우기 | 나, 소유자 결정 | 큼 | KataGo 본 학습의 방식, 질의 비용 약 1/3 (B2) | 같은 벽시계에서 키운 학습과 10x128 처음부터의 학습을 `scripts.rate` 로 비교 |

- 2 와 3 은 한 번의 "정밀도" 비교로 묶는다. 1 과 2·3 은 따로 비교한다 — 한꺼번에 넣으면 무엇이 효과인지 모른다.
- 2 를 하면 GPU 몫이 줄어 4 의 값어치가 커지고, A4(학습 겹치기)의 상한도 바뀐다. 2 → 4 순서를 권한다.
- 측정은 컴퓨터를 비워 두고 한다(`docs/speedup.md` 의 관례). ADR-0013 §9 의 미들 측정 일부는 GPU 를 다른 프로그램이 쓰던 때의 것이다(`docs/speedup.md` 7단계 티켓 03 절).

## 확인하지 못한 것

- 미들 10x128·7×7 의 자가 대국에서 신경망이 차지하는 몫(미니 6x96 의 90% 를 옮겨 썼다)과, 작은 묶음에서 bf16/fp16 추론의 배율. A1 의 기대 효과는 가정한 배율의 산수다.
- bf16 또는 fp16 추론이 학습 결과(Elo)를 떨어뜨리는지. KataGo 가 FP16 추론을 쓴다는 것 [3] 은 학습이 된다는 정황일 뿐 이 저장소의 비교가 아니다.
- PyTorch AMP 문서에서 CUDA bf16 에 `GradScaler` 가 필요 없다는 명시 문장(문서는 fp16 학습에 함께 쓴다고만 쓴다 [5]).
- Torch-TensorRT 의 Windows 지원 범위와 torch 2.15 와의 짝(검색 요약만 [8]). `torch.compile` 의 Windows CUDA 공식 지원 여부(검색 요약만 [7]).
- 고정 메모리·비동기 복사의 PyTorch 문서(읽지 않았다). A3 의 실제 이득.
- KataGo 의 "다음 크기를 같은 데이터로 함께 학습" 의 세부(배치를 공유했는지, 학습 비율). 논문은 같은 데이터, 학습 GPU 하나 더, 손실이 따라잡으면 바꿈까지만 쓴다 [1].
- Net2Net 의 본문(초록만 읽었다) [9].
- B1 의 미니 결과가 고친 계산(`METHODS_VERSION` 2)에서도 같은지, 미들에서도 같은지.

**읽은 방법**

- 원문 PDF 를 받아 `pdftotext` 로 바꾸고 관련 절을 읽음: [1](§2, §5·Table 2, 부록 C·Table 6·7), [4](본문의 AlphaGo Zero 와의 차이 문단).
- 웹 읽기 도구(요약 모형을 거침)로 읽음: [2], [3], [5], [6], [9](초록 페이지).
- 검색 결과의 요약만: [7] 의 Windows CUDA 부분, [8].

## 출처

1. Wu, *Accelerating Self-Play Learning in Go* (KataGo), v5. https://arxiv.org/pdf/1902.10565 (§2 신경망 크기 키우기, §5.1 질의 비용 b·c², Table 2, 부록 C·Table 6·7)
2. KataGo, `README.md`. https://github.com/lightvector/KataGo/blob/master/README.md ("OpenCL vs CUDA vs TensorRT vs ROCm vs ONNX vs Eigen", "Tuning for Performance")
3. KataGo, `cpp/configs/gtp_example.cfg`. https://github.com/lightvector/KataGo/blob/master/cpp/configs/gtp_example.cfg (`cudaUseFP16`, `nnMaxBatchSize`, `numNNServerThreadsPerModel`, `numSearchThreads` 의 주석)
4. Silver 외, *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm* (AlphaZero), 2017. https://arxiv.org/pdf/1712.01815 (본문, AlphaGo Zero 와의 차이: 계속 갱신되는 신경망 하나)
5. PyTorch 2.15 문서, *Automatic Mixed Precision package - torch.amp*. https://docs.pytorch.org/docs/2.15/amp.html ("CUDA Ops that can autocast to float16", "CUDA Ops that can autocast to float32")
6. PyTorch 튜토리얼, *Channels Last Memory Format in PyTorch*. https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html ("Performance Gains")
7. PyTorch 튜토리얼, *How to use torch.compile on Windows CPU/XPU*. https://docs.pytorch.org/tutorials/unstable/inductor_windows.html ; 커뮤니티 `triton-windows`. https://github.com/woct0rdho/triton-windows (검색 요약만)
8. Torch-TensorRT, *Installation*. https://docs.pytorch.org/TensorRT/getting_started/installation.html (플랫폼 표의 "Windows / GPU: Supported (Dynamo only)", 검색 요약만)
9. Chen, Goodfellow, Shlens, *Net2Net: Accelerating Learning via Knowledge Transfer*, ICLR 2016. https://arxiv.org/abs/1511.05641 (초록)
10. 앞선 조사: `docs/research-faster-training.md` (2026-12-01). Gumbel 의 적은 탐색, MiniZero, Reanalyse, 9×9 의 판 크기는 거기에 있다.
