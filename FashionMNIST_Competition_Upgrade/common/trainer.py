"""학습 루프를 담당하는 Trainer.

수업의 Trainer와 같은 기본 입력 형식과 메서드(train, train_step)를 제공한다.
x_test/t_test 자리는 테스트 데이터가 아닌 검증 데이터를 전달한다.
"""
import numpy as np
from common.optimizer import SGD, Momentum, AdaGrad, Adam


class Trainer:
    def __init__(self, network, x_train, t_train, x_test, t_test,
                 epochs=20, mini_batch_size=100, optimizer='SGD',
                 optimizer_param=None, evaluate_sample_num_per_epoch=None, verbose=True):
        self.network = network
        self.verbose = verbose
        self.x_train, self.t_train = x_train, t_train
        self.x_test, self.t_test = x_test, t_test  # 여기서는 '검증' 데이터
        self.epochs = int(epochs)
        self.batch_size = int(mini_batch_size)
        self.evaluate_sample_num_per_epoch = evaluate_sample_num_per_epoch
        classes = {'sgd': SGD, 'momentum': Momentum, 'adagrad': AdaGrad, 'adam': Adam}
        self.optimizer = classes[optimizer.lower()](**(optimizer_param or {'lr': 0.01}))
        self.train_size = len(x_train)
        self.iter_per_epoch = max(int(np.ceil(self.train_size / self.batch_size)), 1)
        self.max_iter = int(self.epochs * self.iter_per_epoch)
        self.current_iter = 0
        self.current_epoch = 0
        self.train_loss_list, self.train_acc_list, self.test_acc_list = [], [], []

    def train_step(self):
        ids = np.random.choice(self.train_size, self.batch_size, replace=True)
        grads = self.network.gradient(self.x_train[ids], self.t_train[ids])
        self.optimizer.update(self.network.params, grads)
        loss = float(self.network.loss(self.x_train[ids], self.t_train[ids]))
        self.train_loss_list.append(loss)
        self.current_iter += 1
        if self.current_iter % self.iter_per_epoch == 0:
            self.current_epoch += 1
            if self.evaluate_sample_num_per_epoch is None:
                xtr, ttr = self.x_train, self.t_train
                xval, tval = self.x_test, self.t_test
            else:
                n = self.evaluate_sample_num_per_epoch
                xtr, ttr = self.x_train[:n], self.t_train[:n]
                xval, tval = self.x_test[:n], self.t_test[:n]
            self.train_acc_list.append(self.network.accuracy(xtr, ttr))
            self.test_acc_list.append(self.network.accuracy(xval, tval))
            if self.verbose:
                print(f'Epoch {self.current_epoch}: train={self.train_acc_list[-1]:.4f} val={self.test_acc_list[-1]:.4f}')
        return loss

    def train(self):
        for _ in range(self.max_iter):
            self.train_step()
        return self.network
