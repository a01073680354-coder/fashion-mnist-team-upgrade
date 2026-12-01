"""Competition 모델 클래스: MultiLayerNetExtend."""
import numpy as np
from collections import OrderedDict
from common.layers import Relu, Sigmoid, Affine, SoftmaxWithLoss, Dropout, BatchNormalization
from common.gradient import numerical_gradient


class MultiLayerNetExtend:
    def __init__(self, input_size, hidden_size_list, output_size,
                 activation='relu', weight_init_std='relu', weight_decay_lambda=0,
                 use_dropout=False, dropout_ration=0.5, use_batchnorm=False):
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size_list = list(hidden_size_list)
        self.hidden_layer_num = len(hidden_size_list)
        self.use_dropout = use_dropout
        self.weight_decay_lambda = weight_decay_lambda
        self.use_batchnorm = use_batchnorm
        self.params = {}
        all_sizes = [input_size] + self.hidden_size_list + [output_size]
        for idx in range(1, len(all_sizes)):
            scale = weight_init_std
            if str(weight_init_std).lower() in ('relu', 'he'):
                scale = np.sqrt(2.0 / all_sizes[idx - 1])
            elif str(weight_init_std).lower() in ('sigmoid', 'xavier'):
                scale = np.sqrt(1.0 / all_sizes[idx - 1])
            self.params['W' + str(idx)] = (scale * np.random.randn(all_sizes[idx - 1], all_sizes[idx])).astype(np.float32)
            self.params['b' + str(idx)] = np.zeros(all_sizes[idx], dtype=np.float32)
        activation_layer = {'relu': Relu, 'sigmoid': Sigmoid}
        self.layers = OrderedDict()
        for idx in range(1, self.hidden_layer_num + 1):
            self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)], self.params['b' + str(idx)])
            if use_batchnorm:
                self.params['gamma' + str(idx)] = np.ones(self.hidden_size_list[idx-1], dtype=np.float32)
                self.params['beta' + str(idx)] = np.zeros(self.hidden_size_list[idx-1], dtype=np.float32)
                self.layers['BatchNorm' + str(idx)] = BatchNormalization(self.params['gamma' + str(idx)], self.params['beta' + str(idx)])
            self.layers['Activation_function' + str(idx)] = activation_layer[activation]()
            if use_dropout:
                self.layers['Dropout' + str(idx)] = Dropout(dropout_ration)
        idx = self.hidden_layer_num + 1
        self.layers['Affine' + str(idx)] = Affine(self.params['W' + str(idx)], self.params['b' + str(idx)])
        self.last_layer = SoftmaxWithLoss()

    # 예측 시 BatchNorm·Dropout은 추론 모드로 사용한다.
    def predict(self, x, train_flg=False):
        for name, layer in self.layers.items():
            if 'Dropout' in name or 'BatchNorm' in name:
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)
        return x

    # 교차 엔트로피 손실에 L2 가중치 감소 항을 더한다.
    def loss(self, x, t, train_flg=False):
        scores = self.predict(x, train_flg=train_flg)
        weight_decay = 0
        for idx in range(1, self.hidden_layer_num + 2):
            W = self.params['W' + str(idx)]
            weight_decay += 0.5 * self.weight_decay_lambda * np.sum(W ** 2)
        return self.last_layer.forward(scores, t) + weight_decay

    # 확률이 아닌 클래스별 점수에서 argmax를 선택해 분류 정확도를 계산한다.
    def accuracy(self, X, T):
        y = np.argmax(self.predict(X, train_flg=False), axis=1)
        if T.ndim != 1:
            T = np.argmax(T, axis=1)
        return float(np.mean(y == T))

    def numerical_gradient(self, X, T):
        grads = {}
        loss_fn = lambda W: self.loss(X, T, train_flg=True)
        for idx in range(1, self.hidden_layer_num + 2):
            for letter in ('W', 'b'):
                key = letter + str(idx)
                grads[key] = numerical_gradient(loss_fn, self.params[key])
            if self.use_batchnorm and idx <= self.hidden_layer_num:
                for letter in ('gamma', 'beta'):
                    key = letter + str(idx)
                    grads[key] = numerical_gradient(loss_fn, self.params[key])
        return grads

    # 순전파 뒤 SoftmaxWithLoss부터 계층을 역순으로 따라가며 오차를 역전파한다.
    def gradient(self, x, t):
        self.loss(x, t, train_flg=True)
        dout = self.last_layer.backward(1)
        for layer in reversed(list(self.layers.values())):
            dout = layer.backward(dout)
        grads = {}
        for idx in range(1, self.hidden_layer_num + 2):
            affine = self.layers['Affine' + str(idx)]
            grads['W' + str(idx)] = affine.dW + self.weight_decay_lambda * self.params['W' + str(idx)]
            grads['b' + str(idx)] = affine.db
            if self.use_batchnorm and idx <= self.hidden_layer_num:
                bn = self.layers['BatchNorm' + str(idx)]
                grads['gamma' + str(idx)] = bn.dgamma
                grads['beta' + str(idx)] = bn.dbeta
        return grads
