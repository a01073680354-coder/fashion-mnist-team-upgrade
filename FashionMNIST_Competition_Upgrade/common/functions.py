"""분류 모델에 사용하는 공통 수학 함수."""
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = np.asarray(x)
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def cross_entropy_error(y, t):
    if y.ndim == 1:
        y = y.reshape(1, -1)
    t = np.asarray(t)
    if t.ndim == 2 and t.shape == y.shape:
        t = np.argmax(t, axis=1)
    return float(-np.mean(np.log(y[np.arange(y.shape[0]), t.reshape(-1).astype(int)] + 1e-7)))
