"""Fashion-MNIST의 gzip/IDX 데이터 로더."""
import gzip
from pathlib import Path
import numpy as np


def load_mnist(path, kind='train'):
    root = Path(path)
    labels_path = root / f'{kind}-labels-idx1-ubyte.gz'
    images_path = root / f'{kind}-images-idx3-ubyte.gz'
    with gzip.open(labels_path, 'rb') as file:
        labels = np.frombuffer(file.read(), dtype=np.uint8, offset=8).copy()
    with gzip.open(images_path, 'rb') as file:
        images = np.frombuffer(file.read(), dtype=np.uint8, offset=16).reshape(len(labels), 784).copy()
    return images, labels
