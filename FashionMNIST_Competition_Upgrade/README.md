# 02. Fashion-MNIST 상세 개발 과정 · 실험 기록 · Competition 가이드

[01. 프로젝트 요약 및 시작 안내](../README.md)

이 문서는 개발 과정과 실험 기록, 실행 방법을 자세하게 정리한 자료입니다.

## 프로젝트 개요

Fashion-MNIST 의류 이미지 분류 모델의 정확도를 개선하기 위해 기존 학습 코드를 정리하고, 다양한 신경망 구조와 하이퍼파라미터를 자동으로 비교하는 실험 환경을 구현하였습니다.

기존 기준 모델을 학습한 이후, `deep_search.py`를 이용하여 **1차 120회, 2차 18회, 최종 5회로 구성된 총 143회의 후보 학습**을 진행하였습니다. 그 결과, 검증 정확도가 가장 높은 모델을 선정하였으며, 최종 테스트 정확도 **90.23%**를 확인하였습니다.

| 구분 | 기존 기준 모델 | 심층 탐색 선정 모델 |
|---|---:|---:|
| 은닉층 구조 | `256 → 256 → 256` | `256 → 256 → 256 → 128` |
| 최고 검증 정확도 | 89.70% | **90.79%** |
| 테스트 정확도 | 89.41% | **90.23%** |
| 최고 성능 Epoch | 18 | 31 |
| 모델 학습 방식 | 기준 설정으로 학습 | 다단계 자동 탐색 후 최종 후보 학습 |

검증 정확도는 **1.09%p**, 테스트 정확도는 **0.82%p 향상되었습니다.** 테스트 이미지 10,000장 중 기존 모델보다 82장을 추가로 정확하게 분류한 결과입니다. 다만 이 수치는 이번 실험과 데이터 분할에서 측정한 결과이며, 다른 실행 환경이나 교수님의 공식 Competition에서 동일한 정확도가 보장된다는 의미는 아닙니다.

> **현재 상태(2026-11-29):** 총 143회의 심층 탐색과 전체 테스트 평가를 완료하였습니다. 추가로 교수님이 제공한 **10장짜리 모의 Competition 코드와 데이터에서 제출 후보 모델 정확도 90%(9/10)**를 확인하였습니다. 기존 모델의 입력 정규화 문제를 해결한 별도의 제출용 PKL을 생성하고 백업하였습니다. **최종 Competition 평가 데이터는 아직 공개되지 않아 최종 결과는 미확인 상태입니다.** `best_summary.json`의 `promoted: false`는 기존 기준 모델을 자동 교체하지 않았다는 의미이며, 별도의 `Competition_Professor` 제출 후보를 준비한 상태와 구별하였습니다.

## 1. 기존 코드 분석 및 개선 목표

초기에 참고한 `final_model_adam.py`는 `TwoLayerNet(784 → 300 → 10)`을 사용하였으며, Adam(학습률 0.001), Batch Size 50, 최대 20 Epoch로 구성되어 있었습니다. 이 코드는 학습 반복문에서 직접 가중치를 업데이트하는 형태였습니다.

팀에서 기준으로 제시한 모델은 이와 별개로 **은닉층 3개, 각 256개 노드**를 사용하는 `784 → 256 → 256 → 256 → 10` 구조였습니다. 초기 참고 코드와 팀 기준 모델은 동일한 코드 또는 동일한 구조로 취급하지 않았습니다.

모델 구조를 반복해서 변경하며 실험할 수 있도록 다음 항목을 중심으로 개선하였습니다.

- `MultiLayerNetExtend`를 사용하여 은닉층 개수와 너비를 리스트로 설정할 수 있도록 구현하였습니다.
- `Trainer`를 활용하여 신경망 구조 설정과 미니배치 학습 과정을 분리하였습니다.
- ReLU, He 초기화, Batch Normalization, Dropout 및 Weight Decay 설정을 적용할 수 있도록 구성하였습니다.
- 매 Epoch 전체 검증 데이터의 정확도를 계산하고, 최고 정확도를 기록한 모델을 PKL 파일로 저장하도록 구현하였습니다.
- CSV와 JSON으로 실험 조건 및 결과를 남겨 여러 모델을 비교할 수 있도록 개선하였습니다.
- 기존 Competition 모델을 보호하기 위해 기준 학습과 신규 탐색의 저장 폴더를 분리하였습니다.

## 2. 데이터 분리 및 평가 기준

공식 Fashion-MNIST 데이터셋은 학습용 이미지 60,000장과 별도 테스트 이미지 10,000장으로 구성되어 있습니다. 학습용 60,000장을 난수 시드 `2026`에 따라 섞은 후 **학습 데이터 50,000장과 검증 데이터 10,000장**으로 분리하였습니다.

모델의 구조, 학습률, Dropout 비율 및 최고 Epoch는 **검증 정확도**를 기준으로 선택하였습니다. 테스트 데이터는 후보 탐색에 사용하지 않고, 최종 모델을 선정한 이후 별도로 평가하였습니다.

다만 동일한 검증 데이터로 많은 후보를 비교하면 검증 성능에 맞춰 설정이 선택될 수 있으므로, 이번 결과는 단일 시드와 데이터 분할에서 얻은 실험 결과로 해석하였습니다. 추가 실험에서는 별도의 반복 검증과 새로운 평가 기준을 검토할 계획입니다.

## 3. 기존 기준 모델 학습

`train_competition.py`를 사용하여 팀 기준 구조를 학습하였습니다.

| 설정 항목 | 기준 모델 구성 |
|---|---|
| 전체 구조 | `784 → 256 → 256 → 256 → 10` |
| Optimizer | Adam |
| Learning Rate | 0.0025 |
| Batch Size | 100 |
| Weight Decay | `5e-7` |
| Dropout | 0.2 |
| Batch Normalization | 적용 |
| 초기화 및 활성화 | He / ReLU |
| 최대 Epoch | 20 |

20 Epoch 학습 결과 **18 Epoch에서 최고 검증 정확도 89.70%**를 기록하였으며, 해당 모델의 **테스트 정확도 89.41%**를 확인하였습니다. 이 모델을 이후 실험의 비교 기준으로 설정하였습니다.

기준 모델의 PKL 파일은 `Competition/network.pkl` 및 `Competition/network_Team5.pkl` 형태로 저장하도록 구성하였습니다.

## 4. 심층 자동 탐색 프로그램 구현

여러 후보를 모두 35 Epoch씩 학습하면 계산량이 커지므로, `deep_search.py`에서 **소규모 탐색 → 중간 후보 재평가 → 전체 데이터 최종 학습**의 3단계 절차를 구현하였습니다.

다음 항목을 후보별로 변경하여 비교하였습니다.

| 비교 요소 | 탐색 내용 |
|---|---|
| 은닉층 개수 | 2~4개 |
| 은닉층 너비 | 64~512개 범위의 대표적인 조합 |
| Optimizer | Adam 유지 |
| Learning Rate | 약 0.00045~0.0056 범위의 후보 |
| Weight Decay | 0부터 `1e-4`까지의 후보 |
| Dropout | 0~0.4 범위의 후보 |
| Batch Size | 64, 100, 128, 160, 256 |
| Batch Normalization | 적용 / 미적용 |
| Learning Rate Schedule | Constant / Step / Cosine |

Adam은 기존 프로젝트에서 선택한 Optimizer를 유지하였습니다. 따라서 이번 143회의 탐색은 **Optimizer 종류 자체를 새로 비교한 실험은 아닙니다.**

학습률 스케줄은 초기에는 같은 학습률을 유지하는 Constant, 일정 구간마다 낮추는 Step, 코사인 함수에 따라 낮추는 Cosine을 비교하도록 구현하였습니다. 후보 간 초기 조건을 일관되게 하기 위해 난수 시드를 고정하였습니다.

### 4-1. 1차 탐색 — 120회

1차 실험에서는 학습 데이터 **12,000장**, 검증 데이터 **3,000장**, **3 Epoch**를 사용하였습니다. 다양한 은닉층 구조와 학습 설정을 짧은 학습으로 비교하여 다음 단계에 사용할 후보를 좁혔습니다.

- 완료한 후보 학습: **120회**
- 최고 검증 정확도: **86.33%**
- 결과 기록: `A_screen_results.csv`

짧은 탐색 결과만으로 최종 모델을 확정하지 않았으며, 높은 검증 정확도를 얻은 후보들을 다음 단계로 넘기도록 구현하였습니다. 이 과정에서는 특정 구조가 선정 결과를 독점하지 않도록 구조별 후보 수에도 제한을 두었습니다.

### 4-2. 2차 탐색 — 18회

1차 실험의 상위 후보 **18개**를 선정하여 학습 데이터 **32,000장**, 검증 데이터 **7,500장**으로 학습을 확대하였습니다. 각 후보는 최대 **10 Epoch** 학습하도록 설정하였습니다.

- 완료한 후보 학습: **18회**
- 최고 검증 정확도: **89.31%**
- 결과 기록: `B_medium_results.csv`

학습 데이터와 Epoch를 늘려 초기 단계에서 높은 성능을 기록한 모델들이 더 긴 학습에서도 좋은 결과를 유지하는지 확인하였습니다. 이 결과를 기준으로 최종 후보 5개를 선정하였습니다.

### 4-3. 최종 전체 학습 — 5회

최종 후보 **5개**에 대해 학습 데이터 **50,000장**, 검증 데이터 **10,000장**을 사용하여 최대 **35 Epoch** 학습하였습니다.

매 Epoch 전체 검증 정확도를 측정하고, 이전 최고 정확도를 넘으면 해당 모델을 PKL 파일로 저장하였습니다. 검증 정확도가 일정 기간 개선되지 않으면 학습을 종료하는 Early Stopping도 적용하였습니다.

- 완료한 후보 학습: **5회**
- 최고 검증 정확도: **90.79%**
- 결과 기록: `C_full_results.csv`

따라서 이번 심층 탐색에서 수행한 학습은 **120 + 18 + 5 = 총 143회**였습니다. 이는 143개의 모델을 모두 전체 데이터로 35 Epoch 학습했다는 뜻이 아니라, 각 단계에서 계산량을 다르게 배분한 후보 학습 횟수입니다.

또한 1차·2차·최종 단계는 데이터 크기와 Epoch가 다르므로, 각 단계의 최고 정확도 차이를 모델 자체의 개선 폭으로 해석하지 않았습니다. **기존 기준 모델과의 개선 폭은 같은 전체 검증 데이터로 평가한 최종 모델 결과를 기준으로 비교하였습니다.**

## 5. 최종 후보 5개 비교 및 최고 모델 선정

`C_full_results.csv`의 실제 학습 기록을 기준으로 최고 검증 정확도 순서대로 정리하였습니다.

| 순위 | 은닉층 구조 | 최고 검증 정확도 | 최고 Epoch |
|---|---|---:|---:|
| 1 | `256 → 256 → 256 → 128` | **90.79%** | 31 |
| 2 | `256 → 256 → 128` | 90.52% | 32 |
| 3 | `512 → 256 → 128 → 64` | 90.26% | 24 |
| 4 | `256 → 256` | 90.17% | 28 |
| 5 | `256 → 256 → 256` | 90.16% | 13 |

1위 모델과 2위 모델의 검증 정확도 차이는 **0.27%p**였습니다. 이 실험에서는 은닉층이 4개인 `256 → 256 → 256 → 128` 구조가 가장 높은 검증 정확도를 기록하였으므로 최종 모델로 선정하였습니다.

### 선정된 모델의 설정

| 항목 | 최종 설정 |
|---|---|
| 전체 구조 | `784 → 256 → 256 → 256 → 128 → 10` |
| Optimizer | Adam |
| Learning Rate | `0.002768736062659755` |
| Batch Size | 100 |
| Batch Normalization | 적용 |
| Dropout | 0.1 |
| Weight Decay | `1e-7` |
| Learning Rate Schedule | Step |
| 학습 Epoch 상한 | 35 |
| 최고 검증 정확도 Epoch | 31 |
| 최고 검증 정확도 | **90.79%** |
| 최종 테스트 정확도 | **90.23%** |

최종 설정에서는 기준 모델보다 은닉층을 하나 더 추가하고 Dropout을 0.2에서 0.1로 낮추었으며, 학습률을 단계적으로 줄이는 Step 스케줄을 적용하였습니다. 다만 여러 조건을 함께 변경하였으므로 정확도 향상이 어느 한 설정 때문이라고 단정하지 않았습니다.

선정된 모델은 다음 파일로 저장되었습니다.

```text
Competition_DeepSearch/deep/candidates/0570dfa8910a.pkl
```

`best_summary.json`에서 `promoted: false`로 기록되었으므로 **새 모델은 선정·저장되었지만 기존 `Competition/network.pkl` 파일은 자동 교체하지 않았습니다.** 이 부분은 모델 선정과 실제 제출용 적용을 구분하여 관리하였습니다.

## 6. 모델 개선 결과

동일한 데이터 분할에서 학습한 기준 모델과 최종 선정 모델의 정확도를 비교하였습니다.

| 평가 항목 | 기준 모델 | 개선 모델 | 변화량 |
|---|---:|---:|---:|
| 검증 정확도 | 89.70% | **90.79%** | **+1.09%p** |
| 테스트 정확도 | 89.41% | **90.23%** | **+0.82%p** |

테스트 데이터 10,000장 가운데 최종 모델은 **9,023장**, 기준 모델은 **8,941장**을 정확히 분류한 결과입니다.

이는 이번 탐색에서 **실제로 높은 정확도를 기록한 모델을 찾았다는 근거**이지만, 아직 다른 난수 시드나 교수님의 별도 평가 데이터에서 같은 개선 폭이 재현되는지는 확인하지 않았습니다.

## 7. 프로젝트 구조 및 결과 파일

프로젝트는 기존 수업 코드를 보존하면서 새로운 실험 코드를 분리하여 관리하도록 구성하였습니다.

```text
FashionMNIST_Competition_Upgrade/
├── train_competition.py         # 기준 모델 학습 / 간단한 구조 비교
├── deep_search.py               # 120 + 18 + 5회 심층 탐색
├── improve_model.py             # 별도 개선 실험 스크립트
├── verify_competition.py        # PKL 재로딩 및 predict/accuracy 자체 점검
├── mnist_reader.py              # Fashion-MNIST gzip 데이터 로드
├── common/
│   ├── multi_layer_net_extend.py
│   ├── trainer.py
│   ├── optimizer.py
│   ├── layers.py
│   └── ...
├── Competition/                 # 기준 모델 및 Competition 준비 파일
│   ├── network.pkl
│   ├── network_Team5.pkl
│   ├── run_summary.json
│   └── ...
├── Competition_DeepSearch/
│   └── deep/
│       ├── A_screen_results.csv
│       ├── B_medium_results.csv
│       ├── C_full_results.csv
│       ├── best_summary.json
│       └── candidates/
│           └── 0570dfa8910a.pkl
└── README.md
```

**참고:** 위의 `Competition/`, `Competition_DeepSearch/`, `candidates/`는 실험을 진행한 로컬 PC에서 생성되는 결과 폴더입니다. 대용량 데이터와 PKL 파일은 GitHub 저장소에 모두 포함된다고 가정하지 않았습니다. 실험 결과 CSV 및 JSON은 로컬 실행 기록을 기준으로 정리하였습니다.

### 결과 파일별 의미

| 파일 | 기록 내용 |
|---|---|
| `A_screen_results.csv` | 1차 후보 120개의 설정 및 검증 정확도 |
| `B_medium_results.csv` | 2차 후보 18개의 설정 및 검증 정확도 |
| `C_full_results.csv` | 최종 후보 5개의 설정 및 검증 정확도 |
| `best_summary.json` | 최고 모델 설정, 최고 Epoch, 테스트 정확도, 적용 여부 |
| `candidates/*.pkl` | 최종 후보의 최고 검증 Epoch 모델 |
| `Competition/network.pkl` | 기존 Competition 준비용 모델(자동 교체 전 기준 모델) |

## 8. 기존 Conda 환경에서 실행하는 방법

기존 수업에서 사용하던 **Conda 환경 `Neural_`를 그대로 사용하였습니다.** 별도의 가상환경을 새로 만들지 않고, 프로젝트의 `common` 모듈을 활용하였습니다.

다음 명령어는 Windows PowerShell에서 프로젝트 폴더로 이동한 후 실행하도록 작성하였습니다.

```powershell
conda activate Neural_
cd "C:\Users\a0107\.vscode\MCU\Neural_net\fashion-mnist-team-upgrade"
```

### 8-0. VS Code ▶ 버튼으로 실행

기존 `Neural_` Conda 환경을 VS Code의 Python 인터프리터로 선택한 후, 실행할 Python 파일을 열어 오른쪽 위 **▶ Run Python File**을 누르면 됩니다. 별도 터미널 명령어 없이 실행할 수 있습니다.

| 실행할 파일 | ▶ 버튼을 누르면 |
|---|---|
| `train_competition.py` | 기준 모델 학습 시작 |
| `deep_search.py` | 기본 `standard` 탐색 시작 (51회) |
| `improve_model.py` | 별도 모델 개선 탐색 시작 |
| `verify_competition.py` | 저장된 모델 정상 작동 여부 점검 |
| `Competition_Code_NeuralNet.py` | 교수님 모의 Competition 평가 실행 |

**주의:** 기존의 143회 탐색은 `deep_search.py --budget deep` 설정을 적용한 결과입니다. 기본 ▶ 실행 시에는 51회 탐색이 시작되며, 재학습 과정에서 기존 결과 파일이 변경될 수 있습니다.

`Competition_Code_NeuralNet.py` 실행 시 `test_data.pkl` 파일을 찾지 못한다면, 코드에서 `Path(__file__).resolve().parent`를 기준으로 파일 경로를 지정하거나 VS Code의 **Python › Terminal: Execute In File Dir** 옵션을 활성화하여 파일이 있는 폴더를 실행 위치로 사용해야 합니다.

### 8-1. 기능 점검

```powershell
python train_competition.py --mode smoke
python verify_competition.py --model Competition_smoke/network_SMOKE.pkl
python deep_search.py --mode smoke
```

Smoke 모드는 가상의 데이터로 학습·저장·불러오기 기능만 확인하도록 구현하였습니다. **Smoke 모드의 정확도는 실제 Fashion-MNIST 성능으로 해석하지 않았습니다.**

### 8-2. 기준 모델 학습

```powershell
python train_competition.py --mode prepare --team 5 --output-dir Competition_Baseline_Recheck
```

기존 `Competition/network.pkl`을 의도치 않게 덮어쓰지 않도록 출력 폴더를 별도로 지정하였습니다. `train_competition.py`의 기본 `prepare` 모드는 기준 설정으로 학습하며, 학습 이후 검증·테스트 정확도를 출력하도록 구현하였습니다.

현재 GitHub 버전의 `train_competition.py`에는 학습 그래프 생성을 위한 Matplotlib 의존성이 남아 있습니다. **`deep_search.py`는 NumPy 및 프로젝트에 포함된 `common` 모듈을 이용하도록 작성하였습니다.** 교수님 PC에 새로운 패키지를 설치하지 않는다는 조건과 관련해서는 공식 평가 프로그램 배포 후 별도의 호환성 확인이 필요합니다.

### 8-3. 심층 탐색 실행

```powershell
python deep_search.py --budget deep --team 5
```

1차 120회, 2차 18회, 최종 5회의 후보 학습을 실행하고, 단계별 결과를 CSV에 저장하도록 구현하였습니다. 동일한 시드·출력 폴더로 다시 실행하면 완료된 후보 기록을 재사용할 수 있도록 구성하였습니다. 단, 개별 모델 학습의 중간 Epoch에서 이어서 학습하는 방식은 아닙니다.

실험 데이터 파일을 자동으로 찾지 못하는 경우 기존 데이터 경로를 명시하여 실행할 수 있도록 하였습니다.

```powershell
python deep_search.py --budget deep --team 5 --data-dir "C:\Users\a0107\.vscode\MCU\Neural_net\fashion-mnist\data\fashion"
```

새 모델을 탐색하는 단계에서는 기존 PKL이 변경되지 않도록 `--promote` 옵션을 사용하지 않았습니다. 최고 모델을 기준 모델과 비교하고 별도로 검증한 뒤 적용하는 방식으로 관리하였습니다.

### 8-4. 저장된 모델 자체 검증

```powershell
python verify_competition.py --model "Competition_DeepSearch/deep/candidates/0570dfa8910a.pkl"
```

`verify_competition.py`는 PKL 파일 불러오기, 예측 결과 형태 `(N, 10)`, 예측값의 유한성 및 `accuracy()` 호출 가능 여부를 검사하도록 구현하였습니다. **이 자체 검사가 교수님의 공식 Competition 프로그램을 통과했다는 뜻은 아닙니다.**

## 교수님 모의 Competition 평가 결과 (2026-11-29)

교수님이 제공한 `Competition_Code_NeuralNet.py`와 `test_data.pkl`로 **5조 제출 후보 모델의 모의 평가**를 진행하였습니다. 모의 데이터는 Fashion-MNIST 이미지 10장으로 구성되었으며, 교수님 코드에서는 `network.accuracy(x_test, t_test)`를 호출하여 정확도를 계산하였습니다.

이번 과정에서 **입력 데이터 전처리 방식의 차이**를 확인하였습니다. 학습 과정에서는 픽셀값을 255로 나누어 `0~1` 범위로 정규화하였지만, 교수님이 제공한 모의 데이터는 원본 픽셀값 `0~255`를 사용하였습니다. 이에 원본 최고 모델을 그대로 보존하면서, 첫 번째 Affine 계층의 가중치를 255로 나눈 **Competition 제출 전용 모델 사본**을 생성하였습니다. 원본 픽셀 입력에서도 학습 당시의 정규화 입력과 같은 예측을 수행하도록 조정한 것입니다.

| 모의 평가 조건 | 정확도 |
|---|---:|
| 원본 최고 모델 + 정규화된 입력 | 90% (9/10) |
| 원본 최고 모델 + 교수님 원본 픽셀 입력 | 50% (5/10) |
| **변환한 제출 후보 모델 + 교수님 원본 픽셀 입력** | **90% (9/10)** |

변환 전후 10개 이미지의 예측 결과가 모두 일치함을 확인하였습니다. 이후 `Competition_Code_NeuralNet.py`의 불러오기 대상을 `network_Team5.pkl`로 변경하고 직접 실행하여 다음 결과를 확인하였습니다.

```text
x_test: (10, 784)
t_test: (10,)
accuracy: 0.9
```

제출 후보는 별도의 `Competition_Professor/network_Team5.pkl` 및 `Competition_Professor/network.pkl`로 저장하였으며, 원본 최고 모델 `Competition_DeepSearch/deep/candidates/0570dfa8910a.pkl`과 기존 기준 모델을 보존하였습니다. 제출 후보 및 관련 실행 자료는 **Team5 Final v1** 백업으로 구분하여 관리하였습니다.

**모의 평가 90%는 이미지 10장에 대한 결과이며, 전체 테스트 이미지 10,000장에서 기록한 90.23%와 별개입니다.** 교수님이 추후 공개할 최종 Competition 데이터에서의 정확도와 다른 평가 환경의 호환성은 아직 검증하지 않았습니다. 또한 Pickle 로딩에는 해당 모델 클래스의 파이썬 모듈 경로가 필요하므로, 최종 실행 환경에서 `common.multi_layer_net_extend` 의존성도 확인해야 합니다.

### 제출 후보 보관 및 환경 호환성

최종 제출 후보는 **원본 픽셀 입력용으로 변환한 `network.pkl`**입니다. 학습 원본 PKL과 변환된 제출 후보, 모의 평가용 `network_Team5.pkl`을 구분해 보관하였습니다. 기존 `Competition/network.pkl`과는 별도 파일이므로 혼동하지 않도록 하였습니다. 재검증 자료와 모델 원본은 **Team5 Final v1 백업**에 보관하였습니다.

NumPy 2 계열에서 생성한 첫 제출 후보는 내부 경로 `numpy._core.multiarray`를 참조하였습니다. 다른 버전에서 발생할 수 있는 로딩 오류를 줄이기 위해 제출 후보의 Pickle 참조를 `numpy.core.multiarray`로 조정한 **호환성 보완 사본**도 준비하였습니다. NumPy 2.3.5에서 변경 전후 예측이 같고 모의 평가 정확도도 **90%(9/10)**로 유지되는 것을 확인하였습니다. **NumPy 1 계열에서는 직접 검증하지 않았습니다.**

호환성 보완 제출 후보 `network.pkl`의 SHA-256은 `842c5dfeccf5a2cf674c39a4d365d4b95baab1aed3e0d45b45ee11bb05f0ffa9`입니다. 해당 PKL은 GitHub에 공개하지 않고 제출용 백업으로 관리하였습니다. 이 파일은 `common.multi_layer_net_extend.MultiLayerNetExtend` 및 `common.layers`에 의존하므로, 최종 평가 PC에서도 호환되는 모듈과 Python·NumPy 환경이 필요합니다.

### 모의 평가 실행 방법

교수님이 제공한 `test_data.pkl`, `Competition_Code_NeuralNet.py` 및 변환한 `network_Team5.pkl`을 같은 폴더에 준비하고, 평가 코드가 `network_Team5.pkl`을 불러오도록 설정하였습니다. 해당 폴더에서 다음과 같이 실행하였습니다.

```powershell
conda activate Neural_
python Competition_Code_NeuralNet.py
```

참고로 `test_data.pkl`은 평가 데이터이므로 **모델 PKL로 교체하거나 삭제하지 않았습니다.** 제출용 `network.pkl`은 이메일 제출에 사용할 후보 파일로 별도 보관하였습니다.

## 9. Competition 제출 준비 및 남은 작업

교수님 안내에 따라 학습된 신경망 객체를 `network.pkl` 형식으로 준비할 수 있도록 구성하였습니다. 팀 번호를 포함한 `network_Team5.pkl` 형태도 지원하였습니다.

현재까지는 다음 작업을 완료하였습니다.

- 기준 모델의 실제 Fashion-MNIST 학습과 정확도 측정을 완료하였습니다.
- 120회·18회·5회의 심층 탐색을 완료하고 결과를 CSV와 JSON에 기록하였습니다.
- 최고 검증 정확도 90.79%, 최종 테스트 정확도 90.23%를 확인하였습니다.
- 최고 모델을 별도 PKL 파일로 저장하였습니다.
- 교수님 모의 Competition 형식에 맞게 정규화 입력 문제를 해결한 **5조 제출용 PKL 사본을 생성하고, 모의 정확도 90%(9/10)를 확인하였습니다.**
- 모델 원본과 제출 후보를 별도 백업하고, NumPy 2 환경에서 호환성 보완 PKL의 예측 일치 여부를 재확인하였습니다.

다음 작업은 아직 진행하지 않았습니다.

- **최고 모델을 실제 제출용 `Competition/network.pkl`로 교체하는 작업**은 자동으로 수행하지 않았습니다.
- **최종 Competition의 새 테스트 데이터와 다른 실행 환경에서의 호환성**은 아직 검증하지 못하였습니다.
- 다른 난수 시드나 추가 독립 데이터에서 같은 성능 향상이 재현되는지는 확인하지 못하였습니다.

최종 평가 데이터와 실행 환경이 공개되면 모델 클래스의 import 경로, Python·NumPy 버전, 데이터 전처리 방식 및 `.pkl` 로딩 동작을 다시 확인할 예정입니다. 또한 이미 확인한 테스트 정확도를 다시 탐색 조건 조정에 반복 사용하지 않도록 주의하겠습니다.

## 10. 정리

이번 개발에서는 기존 신경망 학습 구조를 `Trainer` 중심으로 정리하고, 여러 은닉층 구조와 하이퍼파라미터를 자동으로 비교하는 **3단계 심층 탐색 프로그램**을 구현하였습니다.

총 143회의 후보 학습을 통해 검증 정확도 기준으로 최고 모델을 선정하였으며, 기존 모델의 테스트 정확도 **89.41%**를 **90.23%**까지 개선하였습니다. 또한 실험 조건과 결과를 CSV·JSON으로 저장하여 어떤 설정이 선택되었는지 확인할 수 있도록 구성하였습니다.

단순히 신경망을 한 번 더 학습하는 대신, **여러 설정을 같은 기준에서 비교하고 가장 높은 검증 정확도를 기록한 모델을 선정하는 실험 과정**을 추가하였다는 점에 의미가 있습니다.


## 11. 개발 과정 상세 및 기존 코드와의 차이

### 11-1. 최초 참고 코드 분석

처음 제공받은 `final_model_adam.py`는 `TwoLayerNet(784 → 300 → 10)`을 이용하는 학습 코드였습니다. Adam 학습률 0.001, Batch Size 50, 20 Epoch로 구성되어 있었으며, 직접 작성한 학습 반복문으로 파라미터를 업데이트하였습니다. 학습 손실과 정확도를 그래프로 출력하고, 최종 모델을 PKL로 저장하는 형태였습니다.

이 코드와 팀에서 제시한 **은닉층 3개·각 256개인 기준 모델**은 구조와 설정이 서로 달랐으므로 동일한 결과로 취급하지 않았습니다. 기존 팀의 이전 실험에서 알려진 **검증 90.26%, 테스트 88.83%** 수치도 별도로 보고된 값으로 구분하였습니다.

| 비교 항목 | 최초 참고 코드 | 기준 모델 구현 | 이번 심층 탐색 선정 모델 |
|---|---|---|---|
| 은닉층 | 300 | 256 → 256 → 256 | **256 → 256 → 256 → 128** |
| 모델 클래스 | TwoLayerNet | MultiLayerNetExtend | MultiLayerNetExtend |
| 학습 방식 | 직접 작성한 학습 반복문 | Trainer 기반 | Trainer 기반 자동 탐색 |
| Optimizer | Adam | Adam | Adam |
| Batch Size | 50 | 100 | 100 |
| Learning Rate | 0.001 | 0.0025 | 약 0.002769, Step 스케줄 |
| Dropout | 미사용 | 0.2 | 0.1 |
| 모델 선정 | 최종 시점 중심 | 최고 검증 Epoch 저장 | 후보별 검증 정확도 비교 후 저장 |
| 실험 결과 | 그래프 및 모델 파일 | CSV·그래프·JSON | 143회 비교 CSV·최종 JSON·PKL |

### 11-2. 학습 파이프라인 변경

신경망의 은닉층 개수와 너비를 리스트로 지정할 수 있도록 `MultiLayerNetExtend`를 활용하였습니다. 활성화 함수 ReLU, He 초기화, Batch Normalization, Dropout, Weight Decay를 설정에 따라 적용하도록 구성하였습니다. 출력층은 10개로 설정하여 Fashion-MNIST의 의류 종류 10개를 분류하도록 하였습니다.

반복되는 미니배치 추출과 가중치 갱신을 `Trainer.train_step()`으로 분리하였습니다. 기존에 학습 코드를 구조별로 다시 작성하지 않고, 네트워크 설정을 바꾸어 여러 실험을 진행할 수 있도록 개선하였습니다.

훈련·검증 분리에 사용할 난수 시드를 2026으로 고정하였으며, 매 Epoch 검증 정확도가 최고 기록을 넘으면 해당 시점의 모델을 저장하도록 구현하였습니다. 정확도가 일정 기간 개선되지 않을 때 학습을 종료하는 Early Stopping 기능도 적용하였습니다. 모델 저장 시 임시 파일을 작성한 뒤 교체하여 파일 손상 가능성을 줄였습니다.

`train_competition.py`에서는 실험 결과를 `final_history.csv`, `training_curves.png`, `run_summary.json`으로 기록하고, 최종 테스트 평가 결과를 혼동행렬 및 클래스별 정확도 자료로도 정리하도록 구성하였습니다. 검증 정확도를 기준으로 모델을 선택하고 테스트 데이터는 최종 모델 선택 이후에 평가하도록 구분하였습니다.

### 11-3. 실험 자동화로 확장한 이유

기존에는 정해진 은닉층 구성과 학습 설정을 변경하여 결과를 확인하였으나, 이 방식으로 수십 개 이상의 조합을 비교하면 시간이 많이 필요하였습니다. 이에 각 후보의 신경망 구조·학습률·정규화 조건을 자동으로 변경하고 결과를 CSV에 저장하도록 구현하였습니다.

처음에는 같은 너비 구조를 기준으로 `[256, 256, 128]`, `[256, 192, 128]`, `[256, 128, 128]`, `[256, 128, 64]`, `[192, 128, 64]` 등 대표적인 점감형 구조를 비교할 수 있도록 구성하였습니다. 이후 더 넓은 범위를 평가하기 위해 `deep_search.py`에 120회 → 18회 → 5회로 이어지는 3단계 탐색 과정을 추가하였습니다. **실제로 기록된 143회의 탐색 결과는 `deep_search.py` 실행 결과**입니다.

## 12. 보조 실험 프로그램과 결과 관리

### 12-1. `train_competition.py`

기준 모델의 학습·저장 및 간단한 구조 탐색을 담당하도록 구현하였습니다. `--mode smoke`는 가짜 데이터로 저장 기능을 점검하고, `--mode prepare`는 기준 모델을 실제 Fashion-MNIST로 학습합니다. `--mode search`는 대표 구조 6개와 Adam 하이퍼파라미터 후보 4개를 단계적으로 비교하는 기능입니다.

다음과 같이 별도 출력 폴더를 지정하면 기존 기준 모델 파일을 보호할 수 있습니다.

```powershell
python train_competition.py --mode prepare --team 5 --output-dir Competition_Baseline_Recheck
python train_competition.py --mode search --team 5 --output-dir Competition_Search
```

### 12-2. `improve_model.py`

`improve_model.py`는 심층 탐색에 앞서 별도로 구성한 개선 실험 도구입니다. 은닉층 구조 10개를 비교하고, 상위 구조에 학습률·가중치 감소 및 스케줄 후보를 적용하며, Dropout과 Batch Size를 다시 비교하도록 구현하였습니다. 최종 후보는 학습 50,000장·검증 10,000장으로 재학습하며, 설정에 따라 기존 모델을 백업한 후 교체할 수 있도록 하였습니다.

`screen_results.csv`는 일부 데이터로 진행한 초기 비교 결과이며, `final_results.csv`는 전체 학습 데이터로 재평가한 결과입니다. 후보가 완료될 때마다 결과를 기록하지만, 개별 모델의 중간 Epoch 상태를 그대로 재개하는 기능은 제공하지 않습니다.

```powershell
python improve_model.py --mode smoke
python improve_model.py --mode search --team 5
```

**이 보조 프로그램의 실제 실행 결과를 143회 심층 탐색의 측정값과 혼동하지 않았습니다.** 검증 90.79%와 테스트 90.23%는 `deep_search.py`로 선정한 최고 모델의 실험 기록입니다. 추가 탐색에서 테스트 데이터를 반복적으로 이용해 후보를 고르지 않도록 주의하였습니다.

### 12-3. 결과 파일과 코드의 관계

| 파일 또는 기능 | 용도 |
|---|---|
| `common/multi_layer_net_extend.py` | 신경망 구조 및 학습·예측 인터페이스 |
| `common/trainer.py` | 미니배치 학습, Optimizer 업데이트, Epoch 기록 |
| `common/layers.py` | Affine, ReLU, Batch Normalization, Dropout 등 기본 계층 |
| `train_competition.py` | 기준 모델 학습, 그래프·혼동행렬·CSV 저장 |
| `improve_model.py` | 별도의 구조·하이퍼파라미터 개선 실험 |
| `deep_search.py` | 143회 심층 탐색 및 최고 모델 선정 |
| `verify_competition.py` | Pickle 재로딩, 예측·정확도 함수 자체 점검 |
| `A_screen_results.csv` | 1차 120회 결과 |
| `B_medium_results.csv` | 2차 18회 결과 |
| `C_full_results.csv` | 최종 5회 결과 |
| `best_summary.json` | 최종 모델의 정확도·설정·저장 경로 |

## 13. Competition 제출용 모델 관리와 호환성

### 13-1. 학습 원본과 제출용 모델 구분

심층 탐색 최고 모델은 `Competition_DeepSearch/deep/candidates/0570dfa8910a.pkl`에 저장하였습니다. 이 모델은 픽셀값을 255로 나누어 정규화한 `0~1` 범위의 입력을 기준으로 학습하였습니다.

교수님의 모의 Competition에서는 원본 픽셀 `0~255`를 `network.accuracy(x_test, t_test)`에 직접 전달하였으므로, 학습 원본을 그대로 사용할 때 정확도가 50%(5/10)로 낮아지는 현상을 확인하였습니다. **교수님이 지정한 이미지 입력 방식이나 정확도 계산 방식은 변경하지 않았습니다.** 대신 우리 모델의 첫 번째 Affine 계층 가중치를 255로 나눈 **제출용 모델 사본**을 생성하였습니다. 따라서 원본 픽셀을 그대로 입력받아도 학습 때 사용한 정규화 입력과 동일한 예측을 수행합니다. 평가 코드에서 사용 모델을 `network_Team5.pkl`로 지정한 것은 제출 모델을 선택하기 위한 파일명 설정이며, 데이터 전처리나 채점 방법을 수정한 것은 아닙니다.

최종 제출 후보는 `Competition_Professor/network.pkl` 또는 별도 보관한 `01_EMAIL_SUBMISSION/network.pkl`입니다. 팀명 파일 `network_Team5.pkl`은 교수님 모의 평가에 사용하였습니다. **기존 `Competition/network.pkl`은 기준 모델일 수 있으므로 제출용 후보와 혼동하지 않았습니다.**

### 13-2. 모의 평가와 최종 평가 구분

교수님이 배포한 `test_data.pkl`은 이미지 10장으로 구성되어 있었으며, 수정한 5조 모델을 `Competition_Code_NeuralNet.py`로 실행하여 다음 결과를 확인하였습니다.

```text
x_test: (10, 784)
t_test: (10,)
accuracy: 0.9
```

모의 평가의 90%는 10장 중 9장을 정확히 분류한 결과입니다. 전체 Fashion-MNIST 테스트 10,000장에서 측정한 **90.23%**와는 서로 다른 평가이며, 최종 Competition의 새 데이터에서 같은 정확도가 보장되지는 않습니다.

### 13-3. Python·NumPy 및 Pickle 호환성

제출 후보는 `common.multi_layer_net_extend.MultiLayerNetExtend` 클래스를 Pickle로 저장하였으므로, 불러오는 컴퓨터에서 `common.multi_layer_net_extend`와 `common.layers` 등 관련 모듈이 정상적으로 import되어야 합니다.

또한 최초 제출 후보는 NumPy 2 계열의 `numpy._core.multiarray` 경로를 참조하였으므로, 버전 차이에서 발생할 수 있는 오류를 줄이기 위해 호환성 보완 사본의 참조를 `numpy.core.multiarray`로 조정하였습니다. **NumPy 2.3.5에서는 기존 모델과 예측이 같고 모의 평가 정확도 90%가 유지됨을 확인하였습니다. NumPy 1 환경에서는 직접 실행하지 못했으므로 완전한 호환성을 보장하지 않았습니다.**

현재 호환성 보완 제출 후보 `network.pkl`의 기록된 SHA-256은 다음과 같습니다.

```text
842c5dfeccf5a2cf674c39a4d365d4b95baab1aed3e0d45b45ee11bb05f0ffa9
```

해시값은 파일 자체의 식별을 위한 기록이며, 다른 파일을 사용하거나 다시 직렬화하면 달라질 수 있습니다. **모델 가중치나 모의 데이터는 공개 GitHub에 업로드하지 않고 별도 백업으로 관리하였습니다.**

## 14. 개발 과정 요약

기존 신경망은 은닉층 3개를 사용하는 구조였으며, 테스트 정확도 89.41%를 기록하였습니다. 이후 신경망 구조와 학습률, Dropout, Weight Decay, Batch Size 등을 자동으로 비교하는 심층 탐색 프로그램을 구현하였습니다. 1차 120회, 2차 18회, 최종 5회로 총 143회의 후보 학습을 진행하였으며, 검증 정확도 90.79%를 기록한 `256 → 256 → 256 → 128` 모델을 선정하였습니다. 선정 모델의 전체 테스트 정확도는 90.23%였으며, 기존 모델보다 0.82%p 향상되었습니다. 또한 교수님의 모의 Competition 데이터와 학습 데이터의 입력 형식이 다르다는 점을 확인하고 제출 전용 모델을 변환하여, 모의 평가 10장 중 9장을 맞히는 결과를 확인하였습니다.

## 15. 문서 관리 기준

개발 배경, 모델 구조 변경, 143회 실험 기록, 모의 Competition 결과와 개발 과정 요약을 이 README에 통합하였습니다. 기존의 중복 설명 문서는 삭제하였으며, 프로젝트 요약은 저장소 최상위 [README](../README.md)에 정리하였습니다.

## 16. 강의자료(9~13주차) 기술 비교 실험 — 기존 모델과 별도

강의자료에서 학습한 기술을 실제로 비교할 수 있도록 [`lecture_experiments.py`](lecture_experiments.py)를 별도 추가하였습니다. 이 파일은 **기존 143회 탐색의 재현 결과가 아니며**, 최종 제출 후보 `network.pkl` 및 기존 `Competition` 모델을 저장하거나 교체하지 않습니다.

| 강의 내용 | 새 실험에서 비교하는 항목 | 실험 조건 |
|---|---|---|
| 11주차 매개변수 갱신 | SGD·Momentum·AdaGrad·Adam | 동일한 모델 구조·데이터 분할·초기 난수 시드로 비교. 학습률은 0.0025로 통일 |
| 12주차 가중치 초깃값 | He·Xavier | 동일한 ReLU 신경망에서 초기화만 변경; BatchNorm과 Dropout을 끄고 비교 |
| 13주차 하이퍼파라미터 최적화 | 넓은 범위 무작위 탐색 → 우수 후보 근처 재탐색 | Adam, He, 기준 3개 은닉층 구조를 유지하며 학습률·Weight Decay·Dropout 범위를 조정 |

### 16-1. 실행 방법 및 결과 해석

VS Code에서 `lecture_experiments.py`를 열고 오른쪽 위 **▶ Run Python File**을 누르면 기본적으로 **합성 데이터 기반 `smoke` 점검**을 실행합니다. 실제 Fashion-MNIST 데이터 정확도를 측정하는 동작이 아니며, 결과를 프로젝트 성능이라고 보고해서는 안 됩니다.

Fashion-MNIST 데이터셋이 준비되어 있다면 다음과 같이 전체 비교를 실행할 수 있습니다.

```powershell
python lecture_experiments.py --mode all
```

원하는 비교만 실행하려면 `--mode optimizers`, `--mode initialization`, `--mode refine`를 사용할 수 있습니다. 공통 옵션으로 `--train-limit`, `--val-limit`, `--epochs`, `--refine-count`, `--data-dir`, `--output-dir`를 설정할 수 있습니다.

실험 결과는 기본적으로 `Lecture_Experiments/REAL/`에 `experiment_results.csv`, `epoch_history.csv`, `experiment_summary.json` 및 비교 그래프로 저장됩니다. `smoke` 결과는 `Lecture_Experiments/SMOKE/`에 따로 저장됩니다. 후보 선정에는 검증 정확도를 사용하고 **교수님 모의 Competition 데이터와 공식 테스트 데이터는 이 비교 실험에 사용하지 않습니다.**

**검증 상태:** 합성 데이터로 네 Optimizer, 두 초기화, 넓은 범위·좁은 범위 탐색의 실행·결과 저장을 점검하였습니다. 실제 Fashion-MNIST를 이용한 추가 비교 실험은 아직 실행하지 않았습니다. 따라서 기존 최종 검증 90.79%, 전체 테스트 90.23%, 모의 Competition 90% 수치를 변경하지 않습니다.

### 16-2. 강의자료 적용 여부 구분

역전파·Affine·ReLU·Softmax-with-Loss, Optimizer 4종 클래스, He·Xavier 초기화, Batch Normalization, Dropout, Weight Decay, 미니배치 및 검증 데이터 분리는 기존 코드에서 확인됩니다. 다만 덧셈·곱셈 노드를 이용한 사과 쇼핑 예제 및 수치 미분과 역전파의 별도 기울기 일치 비교 실험은 이 Competition 프로젝트에서 별도로 수행한 내용이 아닙니다.

교수님이 다시 배포한 `Competition_Code_NeuralNet(1).py`는 이전 파일과 비교해 **10조 PKL 저장 예시에 주석 한 줄만 추가**되었습니다. `test_data(1).pkl`, `network_Team10(1).pkl`은 이전 파일과 내용이 완전히 같습니다. 평가 코드의 데이터 읽기 방식과 `network.accuracy(x_test, t_test)` 계산 방식은 변경되지 않았습니다. 따라서 **교수님 평가 코드를 수정하지 않고 제출용 모델을 해당 입력 방식에 맞춘 기존 대응 방법을 유지합니다.**

## 17. 2026-11-21 팀플 안내문 재점검 및 제출 환경

### 17-1. 요구사항별 실제 근거

| 안내문 요구 | 코드·실험 근거 | 판단 |
|---|---|---|
| 교재 4·5·6장 방법, 6층 이하 | `MultiLayerNetExtend`의 순전파/역전파와 은닉층 4개(`256-256-256-128`) | 기본 구성 충족. 학습률 스케줄·Early Stopping의 수업 범위 해당 여부는 별도 확인 필요 |
| 신경망 구조 비교 | `deep_search.py`가 서로 다른 은닉층 개수/너비를 비교 | 143회 탐색 기록에서 구조별 후보 확인 |
| 수동 탐색 후 Randomized Grid Search | 코드에서 기준 모델, 구조·학습률·Dropout 등의 **사전 지정 후보**를 먼저 포함하고 나머지는 랜덤 생성 | 수동으로 범위를 정한 후보와 랜덤 탐색은 확인. 수동 실측 결과를 별도로 독립 수행했다고 주장하지 않음 |
| 훈련·검증만으로 모델 선택 | 공식 학습 60,000장을 50,000/10,000으로 분할, 매 Epoch 검증 정확도로 최고 모델 선택 | 충족 |
| 테스트는 성능 평가에만 사용 | 우승 후보 검증 선별 후 `t10k` 테스트 10,000장으로 90.23% 측정 | 기존 코드 흐름 확인. 최종 테스트 결과로 추가 후보를 재선택하지 않도록 유의 |
| 다양한 수업 기술 비교 | `lecture_experiments.py`에 SGD/Momentum/AdaGrad/Adam, Xavier/He, 범위 축소 탐색 구현 | 별도 비교 **코드 준비**. 실제 Fashion-MNIST 결과는 아직 없음 |
| 제출 코드 주석 필수 | 주요 파이프라인·계층·Optimizer 부분에 설명 주석 추가 | 기존 학습 계산식/결과 변경 없음 |
| 15주 발표·Competition | 안내문 2026-12-08 예정, 팀원 전원 발표 및 PPT 뒤 팀원 소감 첨부 | 코드 외 팀별 준비 사항; 수행 여부는 미확인 |

### 17-2. 143회 실험 결과의 근거와 해석

로컬에서 확보한 `A_screen_results.csv`, `B_medium_results.csv`, `C_full_results.csv`를 다시 확인하였습니다.

| 단계 | 완료 후보 수 | 학습/검증 데이터 | 각 후보 최대 Epoch | 단계 최고 검증 정확도 |
|---|---:|---|---:|---:|
| 1차 | 120 | 12,000 / 3,000 | 3 | 86.33% |
| 2차 | 18 | 32,000 / 7,500 | 10 | 89.31% |
| 최종 | 5 | 50,000 / 10,000 | 35 | **90.79%** |

최종 후보 `0570dfa8910a`의 최적 검증 Epoch는 **31**, 전체 테스트 정확도는 **90.23%**입니다. 단계별 데이터 크기와 학습 횟수가 다르므로 단계별 정확도의 차이를 동일한 조건의 직접적인 성능 향상으로 해석하지 않습니다.

1차에서는 수동으로 정한 기준 설정, 모델 구조, 학습률·규제 후보를 **대조군으로 포함**하고 나머지를 무작위 생성하였습니다. 1차·2차의 검증 정확도 상위 후보를 더 큰 데이터로 재검증하여 최종 5개를 선택하였습니다. 이는 **143회 실제 실험 기록**입니다. 신규 `lecture_experiments.py`의 범위 축소 비교는 **별도 기능**이며 아직 Fashion-MNIST 실측 결과가 없으므로 143회 성과로 합산하지 않습니다.

### 17-3. 교수님 PC 실행 구조와 모델 파일

교수님 지침의 작업 폴더는 `Neural_net/Competition`입니다. 호환성 확인용 **로컬 패키지**를 다음 구조로 별도 준비하였습니다. 이 구성은 공개 GitHub 저장소에 모델 가중치와 교수님 테스트 데이터를 업로드한 것이 아닙니다.

```text
Neural_net/
├── common/
│   ├── __init__.py
│   ├── multi_layer_net_extend.py
│   ├── layers.py
│   └── ... (모델의 나머지 의존 모듈)
└── Competition/
    ├── network.pkl                  # 이메일 제출용 이름 후보
    ├── network_Team5.pkl            # 5조 팀명 포함 이름 후보
    ├── Competition_Code_NeuralNet.py
    ├── Competition_Code_NeuralNet_original.py
    ├── test_data.pkl                # 공개된 모의 10장
    └── PC_Compatibility_Check.py
```

평가 코드의 **데이터 읽기, 입력값 및 `network.accuracy(x_test,t_test)` 호출은 그대로** 유지합니다. 교수님 원본 코드에는 예시로 `network_Team10.pkl`이라는 파일명이 하드코딩되어 있으므로, 평가용 사본에서는 **모델 파일명만 `network_Team5.pkl`로 변경**하였습니다. 교수님 원본도 별도 보관하였습니다. 모델 내부의 첫 번째 Affine 가중치를 조정한 제출용 PKL을 이용해, 교수님이 전달하는 원본 픽셀 `0~255`를 그대로 평가합니다.

```powershell
cd Neural_net\Competition
python Competition_Code_NeuralNet.py
python PC_Compatibility_Check.py
```

**로컬 재현 결과:** Python 3.13.5, NumPy 2.3.5 및 별도로 준비한 호환 `common` 모듈을 사용하여 모의 10장 정확도 **90%(9/10)** 확인. 임의 픽셀 200장에 대해 형태 `(200,10)` 추론과 반복 결과 일치 확인. 이 200장은 실제 정답이 있는 최종 Competition 데이터가 아니며 정확도 90%를 의미하지 않습니다.

**환경상 남은 위험:** 교수님 PC가 동일한 `common.multi_layer_net_extend.MultiLayerNetExtend`와 계층 구현을 제공하는지, NumPy 1 계열에서 Pickle을 읽을 수 있는지 확인하지 못하였습니다. 모델 PKL만 제출할 경우 의존하는 Python 클래스가 없으면 로딩 실패할 수 있습니다. 지원 코드 동봉 가능 여부를 교수님께 확인해야 하며, 실제 제출 방식은 최신 안내에 따릅니다.

### 17-4. 제출 관련 서로 다른 안내의 구분

2026-11-21 팀플 안내문 2·4쪽은 팀명을 포함한 `network_Team5.pkl` 형태, `Neural_net/Competition` 폴더 실행 및 게시판 제출 예시를 명시합니다. 별도 제공된 교수님 `Competition_Code_NeuralNet(1).py` 하단 주석에는 15주 수업 전 이메일로 `network.pkl`을 제출하라는 설명이 있습니다. **이메일과 게시판 모두 제출해야 하는지, 파일 이름을 무엇으로 사용할지는 최신 교수님 지침을 확인해야 합니다.**

두 이름으로 준비한 PKL은 같은 가중치 사본이고, 검증한 SHA-256은 다음과 같습니다.

```text
842c5dfeccf5a2cf674c39a4d365d4b95baab1aed3e0d45b45ee11bb05f0ffa9
```

**학습된 기존 최종 모델은 변경하지 않았습니다.** 추가 비교 실험에서 더 좋은 결과가 나와도 현재 제출 모델을 자동 교체하지 않습니다.

## 참고 자료

- [Fashion-MNIST 공식 데이터셋](https://github.com/zalandoresearch/fashion-mnist)
- [밑바닥부터 시작하는 딥러닝 참고 코드](https://github.com/WegraLee/deep-learning-from-scratch)
- 개발 과정과 실험 기록은 이 README의 11~14절에 정리하였습니다.

> 이 문서는 프로젝트 코드와 실제 실험 기록을 기준으로 작성하였습니다.