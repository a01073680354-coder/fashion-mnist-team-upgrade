"""느리지만 수업 예제와 호환되는 수치 미분."""
import numpy as np


def numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        original = float(x[idx])
        x[idx] = original + h
        right = f(x)
        x[idx] = original - h
        left = f(x)
        grad[idx] = (right - left) / (2*h)
        x[idx] = original
        it.iternext()
    return grad
