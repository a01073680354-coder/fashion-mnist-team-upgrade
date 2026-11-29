# Fashion-MNIST Competition 준비 · 개선 실험

## 이 프로젝트의 목표

Fashion-MNIST를 분류하는 **완전연결 신경망(MLP)**을 학습하고, 교수님이 배포한 Competition 프로그램으로 불러올 수 있는 **학습된 `MultiLayerNetExtend` 객체**를 `.pkl`로 준비하는 것이 1차 목표입니다.

현재 설명된 팀 기준 구조를 기본값으로 사용합니다.

| 항목 | 기본값 |
|---|---|
| 신경망 | `784 → 256 → 256 → 256 → 10` (은닉층 3개) |
| Optimizer | Adam |
| Learning Rate | `0.0025` |
| Weight Decay | `5e-7` |
| Batch Size | `100` |
| Epoch | 최대 `20` |
| 초기화 | He |
| 활성화 함수 | ReLU |
| Batch Normalization | 사용 |
| Dropout | `0.2` |
| 데이터 분리 | 학습 50,000장 / 검증 10,000장 / 최종 테스트 10,000장 |
| 저장 객체 | `common.multi_layer_net_extend.MultiLayerNetExtend` |

> **중요:** 함께 제공된 `final_model_adam.py` 원본은 실제로 `TwoLayerNet(784→300→10)`, Adam 0.001, Batch 50 구조입니다. 위 **256→256→256** 설정은 팀에서 설명한 목표 구조를 반영하여 별도로 구현한 것입니다. 해당 구조를 돌렸을 때 **90.26% / 88.83%가 재현된다고 보장할 수 없습니다.**

## 폴더 구성

```text
FashionMNIST_Competition_Upgrade/
├── train_competition.py            # Trainer 학습, 구조 탐색, 최종 모델 자동 선택
├── verify_competition.py           # pickle 재로딩과 예측 인터페이스 자체 검사
├── mnist_reader.py                 # Fashion-MNIST gzip 데이터 로더
├── common/
│   ├── __init__.py
│   ├── functions.py                # softmax, 교차 엔트로피
│   ├── layers.py                   # Affine, ReLU, BN, Dropout 등
│   ├── optimizer.py                # Adam, SGD, Momentum, AdaGrad
│   ├── gradient.py                 # 수치 미분
│   ├── trainer.py                  # Trainer 기반 학습
│   └── multi_layer_net_extend.py  # Competition 제출용 모델 클래스
├── DEVELOPMENT_LOG.md              # 실제 개선 내용, 발표·보고서용 개발 기록
└── requirements.txt
```

## 0. 설치

Windows VS Code 터미널에서 **이 폴더로 이동**한 후 실행합니다.

```powershell
python -m pip install -r requirements.txt
```

Git이 있으면 공식 Fashion-MNIST 데이터가 없을 경우 자동 다운로드합니다. 이미 `Neural_net/fashion-mnist/data/fashion`에 파일이 있다면 그 경로도 검색합니다. 필요하면 `--data-dir`로 직접 지정할 수 있습니다.

## 1. 모델 저장 테스트 (데이터 없이 바로 가능)

```powershell
python train_competition.py --mode smoke
python verify_competition.py --model Competition_smoke/network_SMOKE.pkl
```

- **무작위 가짜 데이터**로 학습·저장·재로딩·예측 인터페이스만 점검합니다.
- `Competition_smoke/network_SMOKE.pkl`은 **제출용 모델이 아닙니다.** 이 모드의 정확도는 무의미합니다.

## 2. 교수님 연습 Competition용 PKL 준비 (우선 수행)

```powershell
python train_competition.py --mode prepare --team 5
python verify_competition.py --model Competition/network_Team5.pkl
```

`--team 5`는 예시입니다. **실제 팀 번호**를 사용하세요. 기본값도 5이며, 사용 환경에서 조 번호가 다르면 변경해야 합니다.

모델 선택은 검증 데이터로만 진행하고, **선정 이후에만** 테스트 이미지를 읽습니다.

학습이 끝나면 아래 파일을 만듭니다.

```text
Competition/
├── network_Team5.pkl      # 팀 번호 포함 Competition 파일
├── network.pkl            # 교수님 연습 안내에 맞춘 동일 모델 복사본
├── run_summary.json       # 선택 구조/학습률/검증/테스트 정확도
├── final_history.csv      # Epoch별 성능 기록
├── training_curves.png    # 학습/검증 그래프
├── confusion_matrix.csv   # 최종 테스트 예측 혼동행렬
├── confusion_matrix.png
└── per_class_accuracy.csv # 클래스별 테스트 정확도
```

원하는 폴더에 저장하려면 `--output-dir`을 사용합니다. 예를 들어 **Neural_net/Competition**에 바로 저장하고 싶다면:

```powershell
python train_competition.py --mode prepare --team 5 --output-dir "C:\Users\a0107\.vscode\MCU\Neural_net\Competition"
python verify_competition.py --model "C:\Users\a0107\.vscode\MCU\Neural_net\Competition\network_Team5.pkl"
```

> 교수님 안내에 있는 `network.pkl`과 교재의 예시인 `network_TeamN.pkl` 두 파일을 생성하지만, **교수님이 실제 배포한 Competition ZIP의 코드는 아직 제공되지 않아, 그 프로그램에서 실행되는지 확인한 상태는 아닙니다.** 교수님 ZIP을 받으면 별도로 실행해야 합니다. 모델 호환성을 판단하려면 pickle의 클래스 경로, 평가 코드의 입력 정규화 및 호출 방식도 확인해야 합니다.

### 더 빨리 학습·저장 형식을 점검하려면

```powershell
python train_competition.py --mode prepare --team 5 --epochs 2 --batch-size 100
```

정확도는 낮을 수 있으나, **실제 Fashion-MNIST로 생성한 모델**을 확인할 수 있습니다. 최종 정확도용 실험을 하려면 기본 Epoch 등으로 다시 학습하세요.

## 3. 추가 구조 탐색 (기준 모델을 넘어 개선하기)

```powershell
python train_competition.py --mode search --team 5 --search-epochs 3 --epochs 20 --output-dir Competition_Search
```

다음처럼 **모든 층의 너비를 동일하게 고정하는 방식**에서 벗어나 대표적인 점감형/혼합형 구조를 시험합니다.

| 순번 | 은닉층 구조 |
|---|---|
| 1 | `[256, 256, 256]` (기준) |
| 2 | `[256, 256, 128]` |
| 3 | `[256, 192, 128]` |
| 4 | `[256, 128, 128]` |
| 5 | `[256, 128, 64]` |
| 6 | `[192, 128, 64]` |

1차 비교에서는 같은 학습용 12,000장·검증 2,000장을 사용하고, **3 Epoch(기본)** 기준 최고 검증 정확도를 비교합니다. 가장 높은 구조를 선택한 다음, Adam의 학습률 및 가중치 감소 값도 4개 조합으로 비교합니다.

- `(0.0015, 0)`
- `(0.0025, 5e-7)`
- `(0.0035, 1e-6)`
- `(0.0020, 1e-5)`

탐색 결과는 지정한 `Competition_Search` 폴더의 `structure_search.csv`, `hyperparameter_search.csv`로 남깁니다. 모의 Competition용으로 확인한 기존 `Competition/network.pkl`을 덮어쓰지 않도록 출력 폴더를 구분합니다. 그 뒤 선택된 구성으로 **50,000장 전체를 새로 학습**하고 최고 검증 Epoch 모델을 저장합니다.

**시험 데이터는 이 탐색 과정에 사용하지 않습니다.** 1차 탐색에서 가장 좋은 설정이 전체 학습에서도 1위일 것이라고 보장하지는 않으므로 최종 검증 결과를 다시 확인해야 합니다.

## 4. 개선된 모델 선택 과정

- 동일한 시드로 학습·검증 데이터를 무작위 분리하고, 비교 실험의 초기 조건을 고정합니다.
- `Trainer.train_step()`으로 미니배치마다 기울기를 계산하고 Adam으로 업데이트합니다.
- 매 Epoch 전체 검증 데이터의 정확도를 계산합니다.
- 정확도가 개선되면 그 시점의 모델을 `pickle` 파일로 **원자적 저장**합니다.
- 검증 점수가 `--patience` Epoch 동안 개선되지 않으면 학습을 종료합니다. 기본 6이며 `--patience 0`으로 비활성화할 수 있습니다.
- 최종 모델을 저장한 **이후에만** 테스트 파일을 읽어 정확도와 클래스별 오분류 정보를 계산합니다.

## 5. 발표 자료와 보고서

[DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md)에 **기본 학습 방식 → Trainer 기반 학습 → 3층 MLP 확장 → 자동 체크포인트 → 층별 너비 비교 → Competition 파일 검증** 순으로 변경 과정을 기록했습니다. 이 문서의 결과와 구현 내용은 실제 소스에 근거하며, 측정하지 않은 정확도는 적지 않았습니다.

## 주의사항

- 이 버전은 **컴퓨터에서 실행 가능한 코드를 만든 것**이지, 교수님이 배포한 검증 프로그램을 통과했다는 뜻은 아닙니다.
- 교수님의 Competition 모의 평가에서는 **오류 없이 실행되는지**가 우선이라고 했으므로, 먼저 `--mode prepare`와 제출용 PKL 불러오기를 확인하세요.
- 이 모델은 MLP이며 CNN을 사용하지 않습니다. 은닉층 3개와 출력층 1개로 6층 이하 신경망 조건을 만족합니다.
- `.pkl`은 신뢰할 수 있는 파일만 불러와야 합니다.
- 파일과 알고리즘의 교육용 구성은 [Fashion-MNIST 공식 데이터셋](https://github.com/zalandoresearch/fashion-mnist) 및 [밑바닥부터 시작하는 딥러닝 참고 코드](https://github.com/WegraLee/deep-learning-from-scratch)를 참조했습니다.
