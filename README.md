# 01. Fashion-MNIST 모델 업그레이드 · 프로젝트 안내

이 저장소는 Fashion-MNIST 의류 이미지 분류 모델의 성능을 개선하고, 교수님의 Competition 평가에 사용할 모델을 준비하기 위해 구성하였습니다. 기존 신경망을 기준으로 학습 절차를 정리하고, 은닉층과 학습 조건을 자동으로 변경하는 탐색 프로그램을 구현하였습니다.

**상세 개발 과정, 실험 조건, 실행 방법과 결과 분석은 [02. 상세 개발 과정 · 실험 기록 · Competition 가이드](FashionMNIST_Competition_Upgrade/README.md)에 정리하였습니다.**

## 1. 모델 개선 결과

| 평가 항목 | 기존 기준 모델 | 심층 탐색 선정 모델 |
|---|---|---|
| 신경망 | `784 → 256 → 256 → 256 → 10` | **`784 → 256 → 256 → 256 → 128 → 10`** |
| 최고 검증 정확도 | 89.70% | **90.79%** |
| 최종 테스트 정확도 | 89.41% | **90.23%** |
| 최고 검증 Epoch | 18 | 31 |

검증 정확도는 **1.09%p**, 테스트 정확도는 **0.82%p** 향상되었습니다. 데이터 분할과 실험 조건을 고정하여 후보 모델을 비교하였으며, 검증 정확도를 기준으로 최고 모델을 선정하였습니다.

## 2. 작업 진행 순서

1. **기준 모델 학습:** 3개 은닉층, Adam, Batch Normalization 및 Dropout을 사용하여 기준 정확도를 측정하였습니다.
2. **학습 구조 정리:** `MultiLayerNetExtend`와 `Trainer` 기반으로 신경망 구성과 학습 절차를 분리하였습니다.
3. **자동 탐색 구현:** 은닉층 개수와 너비, 학습률, Weight Decay, Dropout, Batch Size, 학습률 스케줄을 비교하도록 구성하였습니다.
4. **143회 심층 탐색:** 1차 120회, 2차 18회, 최종 전체 학습 5회의 단계별 실험을 진행하였습니다.
5. **최고 모델 선정:** `256 → 256 → 256 → 128` 은닉층의 모델을 선정하고, 테스트 정확도 90.23%를 확인하였습니다.
6. **모의 Competition 준비:** 교수님 원본 픽셀 입력 방식에 맞도록 제출용 PKL 사본을 변환하고, 모의 시험에서 **90%(10장 중 9장)**를 확인하였습니다.

143회 실험은 **모든 후보를 35 Epoch 학습한 횟수가 아니라**, 서로 다른 데이터 규모와 학습 횟수로 평가한 **120 + 18 + 5회**의 합계입니다. 테스트 결과와 별도로 기록한 검증 결과를 모델 선정 기준으로 사용하였습니다.

## 3. 주요 코드

| 파일 | 역할 |
|---|---|
| [`train_competition.py`](FashionMNIST_Competition_Upgrade/train_competition.py) | 기준 모델 학습 및 PKL 저장 |
| [`deep_search.py`](FashionMNIST_Competition_Upgrade/deep_search.py) | 3단계 심층 탐색 및 후보 선정 |
| [`improve_model.py`](FashionMNIST_Competition_Upgrade/improve_model.py) | 별도의 개선 실험 도구 |
| [`verify_competition.py`](FashionMNIST_Competition_Upgrade/verify_competition.py) | PKL 재로딩 및 예측 인터페이스 확인 |
| [`common/`](FashionMNIST_Competition_Upgrade/common) | 신경망 클래스, 계층, Optimizer, Trainer |

실험 결과 CSV, JSON, 모델 PKL 및 Fashion-MNIST 원본 데이터는 로컬 컴퓨터에서 별도로 관리하였습니다. **이 저장소의 코드만 다운로드한다고 학습된 최종 PKL이 포함되는 것은 아닙니다.**

## 4. VS Code에서 실행하는 방법

기존 Conda 환경 `Neural_`을 Python 인터프리터로 선택한 후, VS Code에서 실행할 파일을 열고 **오른쪽 위 ▶ Run Python File** 버튼을 누르면 됩니다. 별도의 터미널 명령어를 입력할 필요는 없습니다.

| 실행할 파일 | ▶ 버튼을 누르면 |
|---|---|
| `train_competition.py` | 기준 모델 학습 시작 |
| `deep_search.py` | 기본 `standard` 탐색 시작 (51회) |
| `improve_model.py` | 별도 모델 개선 탐색 시작 |
| `verify_competition.py` | 저장된 모델 정상 작동 여부 점검 |
| `Competition_Code_NeuralNet.py` | 교수님 모의 Competition 평가 실행 |

**주의:** `deep_search.py`의 기존 **143회 탐색은 `--budget deep` 옵션**으로 실행한 결과입니다. ▶ 버튼만 누르면 기본값인 51회 탐색이 실행됩니다. 학습 파일을 재실행하면 기존 결과가 덮어써질 수 있으므로 주의해야 합니다.

`Competition_Code_NeuralNet.py` 실행 시에는 `test_data.pkl`과 `network_Team5.pkl` 경로가 올바른지 확인해야 합니다. 파일 경로를 `Path(__file__).resolve().parent` 기준으로 지정하거나 VS Code의 **Python › Terminal: Execute In File Dir** 설정을 사용하면 작업 폴더 차이로 인한 파일 검색 오류를 피할 수 있습니다.

실행 옵션과 세부 실험 방법은 [02. 상세 개발 기록의 8절](FashionMNIST_Competition_Upgrade/README.md)에 정리하였습니다.

### 수업 기술 비교 실험

9~13주차 강의 내용의 적용 여부를 확인하기 위해 [`lecture_experiments.py`](FashionMNIST_Competition_Upgrade/lecture_experiments.py)를 별도로 추가하였습니다. 기존 143회 탐색과 Competition 제출용 모델을 변경하지 않는 실험입니다.

| 비교 항목 | 내용 |
|---|---|
| Optimizer | SGD, Momentum, AdaGrad, Adam 성능 비교 |
| 초기화 | He, Xavier 초기화 비교 |
| 하이퍼파라미터 | 넓은 범위에서 후보 탐색 후 좋은 후보 주변으로 범위를 좁혀 재탐색 |

**VS Code ▶ 버튼으로 파일을 바로 실행하면 합성 데이터 점검(`smoke`)만 수행합니다. 실제 Fashion-MNIST 비교 실험은 `python lecture_experiments.py --mode all`로 실행해야 하며, 데이터셋이 필요합니다.** 실제 데이터 비교 결과는 아직 측정·확인하지 않았으며, 합성 데이터 점검 수치를 성능 결과로 사용하지 않습니다.

## 5. Competition 준비 상태

교수님이 제공한 `Competition_Code_NeuralNet.py`와 10장 샘플 `test_data.pkl`을 사용해 제출용 `network_Team5.pkl`의 정확도 **90%(9/10)**를 확인하였습니다.

학습 과정에서는 픽셀값을 0~1 범위로 정규화하였으나, 교수님의 모의 코드는 원본 픽셀값 0~255를 전달하였습니다. **교수님의 이미지 입력·정확도 계산 방식은 바꾸지 않았으며**, 학습 원본 PKL을 보존한 채 첫 번째 계층의 가중치를 255로 나눈 제출용 모델 사본을 만들었습니다. 즉, 평가 방식을 수정한 것이 아니라 **우리 모델을 교수님의 평가 방식에 맞춘 것**입니다.

현재 제출 후보는 `network.pkl`이며, 로컬 백업으로 관리하였습니다. 다른 PC에서 PKL을 불러오려면 관련 `common` 모듈 및 Python·NumPy 버전 호환성이 필요합니다. **최종 Competition의 별도 평가 데이터와 실행 환경은 아직 검증하지 않았습니다.**

### 2026-11-21 팀플 안내문 기준 제출 점검

교수님 안내문에는 **교재 4·5·6장의 방법**, **6층 이하 신경망**, **구조 비교·수동 후보 설정 후 Randomized Grid Search**, **훈련·검증 데이터 기반 선택**, **코드 주석**, **팀원 전원 발표**가 요구되어 있습니다. 최종 Competition에는 기존 모의 10장이 아닌 **새로운 Fashion-MNIST 이미지 200장**을 사용합니다.

| 점검 항목 | 확인 결과 |
|---|---|
| 모델 층수 | 입력 784 → 은닉층 256·256·256·128 → 출력 10; 6층 이하 조건 충족 |
| 탐색 근거 | 수동 지정한 기준 후보·구조·학습률 후보에 무작위 조합을 더해 120→18→5회로 선별; 기존 143회 기록 유지 |
| 코드 주석 | 학습·검증 분리, 계층, 기울기 갱신, 모델 선정 등 주요 부분에 간단한 설명을 추가 |
| 별도 강의 기술 비교 | Optimizer 4종, He/Xavier, 범위 축소 재탐색 코드 준비; **추가 Fashion-MNIST 비교 실측은 아직 없음** |
| 교수님 PC 호환성 | `Neural_net/Competition` 구조에서 Python 3.13.5/NumPy 2.3.5로 모의 9/10 재현; 실제 교수님 PC 및 NumPy 1 환경은 미검증 |
| 파일명·제출 | 안내문에 팀별 `network_Team5.pkl` 예시, 교수님 평가 스크립트 주석에 이메일 `network.pkl` 안내가 공존하므로 **최신 공지 확인 필요** |

제출 전에는 교수님 PC에서 `common.multi_layer_net_extend` 및 `common.layers`가 import되는지 점검해야 합니다. `network.pkl`에 저장된 **모델 객체를 불러오는 데 해당 Python 코드가 필요**하므로 PKL 단독으로 모든 PC에서 동작한다고 보장할 수 없습니다. 교수님 평가 코드의 이미지 입력·정확도 계산은 변경하지 않았고, 제출용 모델만 원본 픽셀 입력에 맞추었습니다.

`Step` 학습률 조정과 Early Stopping은 본 프로젝트에서 사용한 학습 관리 방식이지만, 안내문의 **교재 4~6장만 활용** 조건에 포함되는지는 교수님 확인이 필요합니다. 판정 전에는 학습된 최종 모델을 변경하지 않습니다.

세부 근거와 PC 평가용 폴더 구성은 [02. 상세 개발 기록의 17절](FashionMNIST_Competition_Upgrade/README.md)에 정리하였습니다.

## 6. 문서 확인 순서

**01. 현재 README**에서 프로젝트 목적과 작업 흐름, 주요 결과를 확인할 수 있습니다.

**02. [상세 개발 과정 · 실험 기록 · Competition 가이드](FashionMNIST_Competition_Upgrade/README.md)**에서 세부 실험 설정, 최종 후보 비교, 모의 Competition 검증과 개발 과정 요약을 확인할 수 있습니다.

## 참고 자료

- [Fashion-MNIST 공식 데이터셋](https://github.com/zalandoresearch/fashion-mnist)
- [밑바닥부터 시작하는 딥러닝 참고 코드](https://github.com/WegraLee/deep-learning-from-scratch)

> 기존 모델의 기록과 이번 심층 탐색의 실측 결과를 구분하여 작성하였습니다.
