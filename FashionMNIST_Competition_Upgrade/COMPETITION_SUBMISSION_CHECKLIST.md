# 5조 Fashion-MNIST Competition 제출 전 점검

## 현재 확인된 결과

기존 모델의 테스트 정확도는 **89.41%**였으며, 143회의 단계별 탐색으로 선정한 최고 모델의 검증 정확도 **90.79%**, 전체 테스트 정확도 **90.23%**를 확인하였습니다.

교수님이 배포한 `Competition_Code_NeuralNet.py`와 `test_data.pkl`(이미지 10장)을 사용하여 수정된 `network_Team5.pkl`을 실행한 결과 **`accuracy: 0.9`(9장 정답)**를 확인하였습니다. 이 수치는 10장짜리 모의 데이터의 결과이며, 향후 공개될 최종 평가 데이터의 정확도를 보장하지 않습니다.

## 제출 후보 모델

- 모델 클래스: `common.multi_layer_net_extend.MultiLayerNetExtend`
- 은닉층 구조: `[256, 256, 256, 128]`
- 입력 형식: Fashion-MNIST 원본 픽셀 `0~255`
- 제출 파일명: **`network.pkl`**
- 모의 평가 시 팀명 파일명: `network_Team5.pkl`
- 제출용 모델 SHA-256: `842c5dfeccf5a2cf674c39a4d365d4b95baab1aed3e0d45b45ee11bb05f0ffa9`

학습 모델은 정규화 입력을 사용하였으나 교수님 모의 평가 데이터는 원본 픽셀을 사용하였습니다. 따라서 첫 번째 Affine 계층 가중치를 255로 나눈 제출용 사본을 만들었습니다. **정규화된 입력으로 평가하는 학습 원본 PKL을 제출용 파일과 혼동하지 않도록 주의하였습니다.**

## NumPy 버전 차이 대비 및 백업

원래 제출 후보 PKL은 NumPy 2의 `numpy._core.multiarray` 경로를 참조하였습니다. 교수님 PC가 NumPy 1을 사용한다면 모듈 경로가 맞지 않을 수 있어, **제출용 사본의 참조를 `numpy.core.multiarray`로 조정하였습니다.**

가중치와 모델 구조를 유지하면서 **NumPy 2.3.5에서 예측 결과가 동일하고 모의 정확도도 90%(9/10)로 유지됨**을 확인하였습니다. 다만 **NumPy 1에서 직접 실행한 것은 아니므로 호환성을 보장할 수 없습니다.** 평가 PC의 `common.multi_layer_net_extend`, `common.layers` 구현도 확인해야 합니다.

제출용 `network.pkl`, 로컬 모의 평가 파일 및 학습 원본 PKL을 구분한 백업 ZIP을 별도로 준비하였습니다. **제출 후보 PKL과 교수님의 `test_data.pkl`은 공개 GitHub 저장소에 업로드하지 않았습니다.**

## 제출 전에 확인할 사항

1. 제출용 `network.pkl`은 기존 학습 원본이 아닌 **원본 픽셀 입력용으로 변환한 파일**인지 확인합니다.
2. 교수님 공지에 따라 **15주 수업 전**, 이메일 제목을 조 이름으로 작성하고 `network.pkl`을 첨부합니다. 최신 공지의 파일명과 기한을 다시 확인합니다.
3. `test_data.pkl`과 예시 모델 `network_Team10.pkl`은 **제출 파일이 아닙니다.**
4. 평가 PC에서 `common.multi_layer_net_extend` 및 `common.layers` 등 PKL에서 참조한 클래스를 불러올 수 있는지 확인합니다. 모델이 로컬 PC에서는 정상 작동하더라도 **다른 컴퓨터의 Python/NumPy 버전이나 `common` 클래스 구현에 따라 로드 오류 또는 출력 차이**가 발생할 수 있습니다.
5. 교수님이 새로운 평가 데이터와 실행 환경을 공개하면 **최종 Competition을 다시 실행**하여 정확도를 확인합니다.
6. 제출 후보 `network.pkl`의 SHA-256이 `842c5dfeccf5a2cf674c39a4d365d4b95baab1aed3e0d45b45ee11bb05f0ffa9`인지 검사하여 다른 파일을 잘못 제출하지 않도록 확인합니다.

## 로컬 재검증

제출 모델과 별도로 준비한 로컬 모의 테스트 폴더(`Competition_Code_NeuralNet_Team5.py`, `network_Team5.pkl`, `test_data.pkl`, `common/`)에서 다음을 실행합니다.

```powershell
conda activate Neural_
python Competition_Code_NeuralNet_Team5.py
```

확인된 모의 평가 결과는 다음과 같습니다.

```text
x_test: (10, 784)
t_test: (10,)
accuracy: 0.9
```

이 문서는 **모의 평가 호환성 검증 결과를 기록한 체크리스트**이며, 공식 최종 Competition 통과를 주장하는 문서가 아닙니다.