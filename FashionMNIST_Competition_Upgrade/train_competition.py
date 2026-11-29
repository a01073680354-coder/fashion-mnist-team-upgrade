"""Fashion-MNIST Competition 연습 및 구조 개선 실험.

실행 예시:
  python train_competition.py --mode smoke
  python train_competition.py --mode prepare --team 5
  python train_competition.py --mode search --team 5

모델 선택에는 train/validation만 사용하고 test는 마지막에 한 번 평가한다.
저장 객체는 common.multi_layer_net_extend.MultiLayerNetExtend 클래스이다.
"""
import argparse
import csv
import copy
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
if '--show' not in sys.argv:
    matplotlib.use('Agg')  # 기본은 GUI 대기 없이 PNG 저장
import matplotlib.pyplot as plt
import numpy as np

from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
from mnist_reader import load_mnist

ROOT = Path(__file__).resolve().parent
STRUCTURE_CANDIDATES = [
    [256, 256, 256],  # 기준 구조
    [256, 256, 128],
    [256, 192, 128],
    [256, 128, 128],
    [256, 128, 64],
    [192, 128, 64],
]


def parse_args():
    p = argparse.ArgumentParser(description='Fashion-MNIST Trainer / Competition 모델 준비')
    p.add_argument('--mode', choices=['prepare', 'search', 'smoke'], default='prepare')
    p.add_argument('--team', type=int, default=5, help='팀 번호. 반드시 실제 팀 번호로 변경')
    p.add_argument('--data-dir', type=Path, default=None, help='Fashion-MNIST gzip 파일 위치')
    p.add_argument('--output-dir', type=Path, default=None, help='network_TeamN.pkl 저장 폴더')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--search-epochs', type=int, default=3)
    p.add_argument('--batch-size', type=int, default=100)
    p.add_argument('--lr', type=float, default=0.0025)
    p.add_argument('--weight-decay', type=float, default=5e-7)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--patience', type=int, default=6, help='검증 정확도 정체 시 종료할 Epoch 수(0이면 미사용)')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--no-batchnorm', action='store_true')
    p.add_argument('--no-dropout', action='store_true')
    p.add_argument('--skip-test', action='store_true', help='최종 테스트 정확도 계산 생략')
    p.add_argument('--show', action='store_true', help='PNG 저장 후 그래프 창 표시')
    return p.parse_args()


def resolve_data_dir(provided):
    locations = []
    if provided:
        locations.append(provided)
        locations.append(provided / 'data' / 'fashion')
    for base in [ROOT, ROOT.parent, ROOT.parent / 'Neural_net']:
        locations.extend([base / 'fashion-mnist' / 'data' / 'fashion', base / 'data' / 'fashion'])
    marker = 'train-images-idx3-ubyte.gz'
    for folder in locations:
        if (folder / marker).is_file():
            return folder
    if provided:
        raise FileNotFoundError(f'{provided}에서 Fashion-MNIST 데이터를 찾지 못했습니다.')
    repo = ROOT / 'fashion-mnist'
    if repo.exists():
        raise FileNotFoundError('fashion-mnist 폴더는 있지만 data/fashion 데이터 파일이 없습니다.')
    print('Fashion-MNIST 공식 GitHub 저장소에서 데이터 다운로드')
    subprocess.run(['git', 'clone', '--depth', '1',
                    'https://github.com/zalandoresearch/fashion-mnist.git', str(repo)], check=True)
    return repo / 'data' / 'fashion'


def load_dataset(path, seed):
    x, t = load_mnist(path, kind='train')
    x = x.astype(np.float32) / 255.0
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(len(x))
    split = 50000 if len(x) >= 60000 else max(1, min(len(x) - 1, int(len(x) * 5 / 6)))
    train_idx, val_idx = shuffled[:split], shuffled[split:]
    return (x[train_idx], t[train_idx], x[val_idx], t[val_idx])


def load_test_dataset(path):
    # 모델 선택과 학습이 모두 끝나고 나서만 테스트 파일을 읽는다.
    x_test, t_test = load_mnist(path, kind='t10k')
    return x_test.astype(np.float32) / 255.0, t_test


def make_network(hidden, decay, dropout, use_bn=True, use_dropout=True):
    return MultiLayerNetExtend(
        input_size=784,
        hidden_size_list=list(hidden),
        output_size=10,
        activation='relu',
        weight_init_std='he',
        weight_decay_lambda=decay,
        use_batchnorm=use_bn,
        use_dropout=use_dropout,
        dropout_ration=dropout,
    )


def predict_classes(network, x, batch=512):
    parts = []
    for begin in range(0, len(x), batch):
        parts.append(np.argmax(network.predict(x[begin:begin + batch], train_flg=False), axis=1))
    return np.concatenate(parts)


def accuracy_batched(network, x, labels, batch=512):
    labels = np.asarray(labels)
    if labels.ndim == 2:
        labels = np.argmax(labels, axis=1)
    correct = 0
    for begin in range(0, len(x), batch):
        scores = network.predict(x[begin:begin + batch], train_flg=False)
        predicted = np.argmax(scores, axis=1)
        correct += int(np.count_nonzero(predicted == labels[begin:begin + batch]))
    return correct / len(labels)


def save_pickle_atomic(network, filename):
    filename.parent.mkdir(parents=True, exist_ok=True)
    tmp = filename.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(network, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, filename)


def save_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def fit_with_trainer(train_x, train_t, val_x, val_t, hidden, config,
                     epochs, out=None, filename=None, keep_history=True, quiet=False):
    # 학습 모델을 매번 새로 생성하여 후보 간 가중치가 섞이지 않게 한다.
    np.random.seed(config['seed'])
    network = make_network(hidden, config['decay'], config['dropout'],
                           use_bn=config['batchnorm'], use_dropout=config['use_dropout'])
    trainer = Trainer(
        network, train_x, train_t,
        val_x, val_t,  # Trainer의 x_test 자리에 검증 데이터를 전달. 실제 test와 구분!
        epochs=epochs,
        mini_batch_size=config['batch_size'],
        optimizer='adam', optimizer_param={'lr': config['lr']},
        evaluate_sample_num_per_epoch=512,
        verbose=False,
    )
    best_accuracy, best_epoch = -1.0, 0
    best_network, history, non_improving = None, [], 0
    for _ in range(trainer.max_iter):
        loss = trainer.train_step()  # 교수님이 지정한 Trainer로 학습
        if trainer.current_iter % trainer.iter_per_epoch != 0:
            continue
        epoch = trainer.current_epoch
        val_acc = accuracy_batched(network, val_x, val_t)
        train_acc = accuracy_batched(network, train_x[:2000], train_t[:2000])
        history.append((epoch, float(loss), float(train_acc), float(val_acc)))
        if not quiet:
            print(f'Epoch {epoch:2d} | loss {loss:.4f} | train(2000) {train_acc:.2%} | val {val_acc:.2%}')
        if val_acc > best_accuracy:
            best_accuracy, best_epoch = val_acc, epoch
            non_improving = 0
            best_network = copy.deepcopy(network)
            if out is not None and filename is not None:
                save_pickle_atomic(best_network, out / filename)
        else:
            non_improving += 1
        if config['patience'] and non_improving >= config['patience']:
            if not quiet:
                print(f'검증 정확도가 {config["patience"]} Epoch 개선되지 않아 학습 종료')
            break
    if out is not None and keep_history:
        save_csv(out / 'final_history.csv', ['epoch', 'batch_loss', 'train_acc_2000', 'validation_acc'], history)
        save_training_plot(out / 'training_curves.png', history)
    return {'best_val': best_accuracy, 'best_epoch': best_epoch,
            'best_net': best_network, 'history': history,
            'completed_epochs': trainer.current_epoch}


def save_training_plot(path, history):
    epochs = [r[0] for r in history]
    fig, ax = plt.subplots(figsize=(8.6, 5.3))
    ax.plot(epochs, [r[2] * 100 for r in history], marker='o', label='Train (2,000 samples)')
    ax.plot(epochs, [r[3] * 100 for r in history], marker='s', label='Validation (all)')
    ax.set(xlabel='Epoch', ylabel='Accuracy (%)', title='Training and validation accuracy')
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def search_candidates(x_train, t_train, x_val, t_val, args, output):
    # 탐색 데이터는 고정해서 구조에 따른 차이를 비교한다. 테스트 데이터는 사용하지 않는다.
    x_small, t_small = x_train[:12000], t_train[:12000]
    xv_small, tv_small = x_val[:2000], t_val[:2000]
    rows = []
    print('\n[1] 은닉층 구성 비교: 고정 폭에서 층별 너비 변화로 확장')
    for hidden in STRUCTURE_CANDIDATES:
        model = fit_with_trainer(x_small, t_small, xv_small, tv_small, hidden,
                                 {'seed': args.seed, 'lr': args.lr, 'decay': args.weight_decay,
                                  'dropout': args.dropout, 'batchnorm': not args.no_batchnorm,
                                  'use_dropout': not args.no_dropout,
                                  'batch_size': args.batch_size, 'patience': 0},
                                 epochs=args.search_epochs, quiet=True)
        rows.append(('structure', '-'.join(map(str, hidden)), args.lr, args.weight_decay,
                     model['best_epoch'], model['best_val']))
        print(f'  {str(hidden):24s} 최고 검증 정확도 {model["best_val"]:.2%} (Epoch {model["best_epoch"]})')
    save_csv(output / 'structure_search.csv',
             ['stage', 'hidden', 'learning_rate', 'weight_decay', 'best_epoch', 'best_val_accuracy'], rows)
    winner = max(rows, key=lambda r: r[-1])
    selected_hidden = [int(v) for v in winner[1].split('-')]
    print('선택된 구조:', selected_hidden)

    print('\n[2] Adam 학습률·가중치 감소 후보 비교')
    param_candidates = [(0.0015, 0.0), (0.0025, 5e-7), (0.0035, 1e-6), (0.0020, 1e-5)]
    param_rows = []
    for lr, decay in param_candidates:
        res = fit_with_trainer(x_small, t_small, xv_small, tv_small, selected_hidden,
                               {'seed': args.seed, 'lr': lr, 'decay': decay,
                                'dropout': args.dropout, 'batchnorm': not args.no_batchnorm,
                                'use_dropout': not args.no_dropout,
                                'batch_size': args.batch_size, 'patience': 0},
                               epochs=args.search_epochs, quiet=True)
        param_rows.append((lr, decay, res['best_epoch'], res['best_val']))
        print(f'  lr={lr:.5f} decay={decay:g}: 검증 {res["best_val"]:.2%}')
    save_csv(output / 'hyperparameter_search.csv',
             ['learning_rate', 'weight_decay', 'best_epoch', 'best_val_accuracy'], param_rows)
    best_params = max(param_rows, key=lambda row: row[-1])
    print('선택 학습률:', best_params[0], '가중치 감소:', best_params[1])
    return selected_hidden, float(best_params[0]), float(best_params[1]), rows, param_rows


def save_confusion_matrix(path, true, predicted):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (true.astype(int), predicted.astype(int)), 1)
    save_csv(path.with_suffix('.csv'),
             ['actual/predicted'] + list(range(10)), [[i] + row.tolist() for i, row in enumerate(matrix)])
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    image = ax.imshow(matrix, cmap='Blues')
    ax.set(xlabel='Predicted class', ylabel='Actual class', title='Fashion-MNIST confusion matrix')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    fig.colorbar(image, ax=ax)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)
    return matrix


def smoke_data(seed):
    rng = np.random.RandomState(seed)
    x = rng.randn(100, 784).astype(np.float32)
    t = rng.randint(0, 10, size=100)
    xv = rng.randn(30, 784).astype(np.float32)
    tv = rng.randint(0, 10, size=30)
    return x, t, xv, tv


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.search_epochs < 1:
        raise ValueError('epochs, batch-size, search-epochs는 양수여야 합니다.')
    if not (0 <= args.dropout < 1):
        raise ValueError('dropout은 0 이상 1 미만이어야 합니다.')
    output = args.output_dir or ROOT / ('Competition_smoke' if args.mode == 'smoke' else 'Competition')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == 'smoke':
        print('점검 모드: 실제 정확도를 측정하지 않고 가짜 데이터로 기능만 확인')
        xtr, ttr, xv, tv = smoke_data(args.seed)
    else:
        folder = resolve_data_dir(args.data_dir)
        xtr, ttr, xv, tv = load_dataset(folder, args.seed)
    print(f'학습: {xtr.shape} | 검증: {xv.shape} | 테스트: 모델 선택 후 평가')

    if args.mode == 'search':
        hidden, lr, decay, structure_rows, hyper_rows = search_candidates(xtr, ttr, xv, tv, args, output)
    elif args.mode == 'smoke':
        hidden, lr, decay = [16, 16, 16], args.lr, args.weight_decay
        structure_rows, hyper_rows = [], []
    else:
        hidden, lr, decay = [256, 256, 256], args.lr, args.weight_decay
        structure_rows, hyper_rows = [], []

    config = {'seed': args.seed, 'lr': lr, 'decay': decay,
              'dropout': args.dropout, 'batchnorm': not args.no_batchnorm,
              'use_dropout': not args.no_dropout, 'batch_size': args.batch_size,
              'patience': (0 if args.mode == 'smoke' else args.patience)}
    filename = 'network_SMOKE.pkl' if args.mode == 'smoke' else f'network_Team{args.team}.pkl'
    final_epochs = 2 if args.mode == 'smoke' else args.epochs
    print(f'\n[Final] 은닉층={hidden}, Adam lr={lr:g}, decay={decay:g}, '
          f'batch={args.batch_size}, epochs={final_epochs}, BN={config["batchnorm"]}, dropout={config["use_dropout"]}')
    trained = fit_with_trainer(xtr, ttr, xv, tv, hidden, config, final_epochs,
                               out=output, filename=filename)
    chosen = trained['best_net']
    print(f'최고 검증 정확도: {trained["best_val"]:.2%}, Epoch: {trained["best_epoch"]}')
    print(f'저장된 모델: {output / filename}')
    if args.mode != 'smoke':
        # 연습 안내는 network.pkl, 최종 제출 예시는 network_TeamN.pkl로 명시되어 있어 둘 다 생성.
        shutil.copy2(output / filename, output / 'network.pkl')
        print('연습용 추가 저장:', output / 'network.pkl')

    test_acc, xt, tt = None, None, None
    if args.mode != 'smoke' and not args.skip_test:
        # 테스트 데이터 파일은 모델과 최고 Epoch가 확정된 다음에만 읽는다.
        xt, tt = load_test_dataset(folder)
        predicted = predict_classes(chosen, xt)
        test_acc = float(np.mean(predicted == tt))
        print(f'최종 테스트 정확도: {test_acc:.2%}')
        cm = save_confusion_matrix(output / 'confusion_matrix.png', tt, predicted)
        per_class = np.diag(cm) / np.maximum(np.sum(cm, axis=1), 1)
        save_csv(output / 'per_class_accuracy.csv', ['class_id', 'accuracy'],
                 [[i, round(float(v), 6)] for i, v in enumerate(per_class)])
    else:
        print('테스트 정확도: 점검 모드 또는 --skip-test 옵션으로 생략')

    summary = {
        'mode': args.mode, 'team_number': args.team, 'model_class': 'common.multi_layer_net_extend.MultiLayerNetExtend',
        'hidden_layers': hidden, 'optimizer': 'Adam', 'learning_rate': lr, 'weight_decay': decay,
        'batch_size': args.batch_size, 'dropout_ratio': args.dropout if config['use_dropout'] else 0,
        'batch_normalization': config['batchnorm'], 'best_validation_accuracy': float(trained['best_val']),
        'best_epoch': trained['best_epoch'], 'completed_epochs': trained['completed_epochs'],
        'test_accuracy': test_acc, 'train_images': len(xtr), 'validation_images': len(xv),
        'test_images': (0 if xt is None else len(xt)), 'seed': args.seed,
        'model_file': filename, 'competition_official_zip_verified': False,
    }
    (output / 'run_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    if args.show:
        image = plt.imread(output / 'training_curves.png')
        plt.imshow(image); plt.axis('off'); plt.show()
    print('\n결과 파일 확인:', output)
    print('※ 교수가 배포한 Competition 실행 ZIP과의 실제 호환성은 아직 검증하지 않았습니다.')


if __name__ == '__main__':
    main()
