"""PKL 재로딩과 예측 인터페이스를 점검합니다."""
import argparse
import pickle
from pathlib import Path
import numpy as np

from common.multi_layer_net_extend import MultiLayerNetExtend


# PKL을 다시 로드해 출력 차원·수치 유한성·accuracy() 인터페이스를 확인한다.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, default=Path(__file__).resolve().parent / 'Competition' / 'network_Team5.pkl')
    args = parser.parse_args()
    if not args.model.exists():
        raise FileNotFoundError(args.model)
    with args.model.open('rb') as file:
        net = pickle.load(file)
    assert isinstance(net, MultiLayerNetExtend), f'잘못된 모델 클래스: {type(net)!r}'
    data = np.zeros((4, 784), dtype=np.float32)
    prediction = net.predict(data, train_flg=False)
    assert prediction.shape == (4, 10), f'출력 차원이 잘못됨: {prediction.shape}'
    assert np.isfinite(prediction).all(), 'NaN/Inf 출력 발견'
    assert np.isfinite(net.accuracy(data, np.zeros(4, dtype=np.int64)))
    assert np.isfinite(net.accuracy(data, np.eye(10)[np.zeros(4, dtype=int)]))
    print('[통과] pickle 읽기, 클래스, predict() 출력, 정수/원핫 레이블 정확도')
    print('은닉층 구조:', net.hidden_size_list)
    print('저장된 파일:', args.model)
    print('주의: 교수님 Competition_Code_NeuralNet.py는 별도로 실행해야 합니다.')


if __name__ == '__main__':
    main()
