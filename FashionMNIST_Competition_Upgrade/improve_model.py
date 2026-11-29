"""Fashion-MNIST 다단계 성능 개선 실험 - 설치 없이 NumPy + 제공된 common 모듈 사용.

모델 선정: 검증 데이터만 사용합니다. 선택된 한 모델만 마지막에 테스트합니다.
안전 장치: 기존 Competition/network.pkl은 검증/테스트 정확도가 모두 개선된 경우에만 백업 후 교체합니다.

예시:
  python improve_model.py --mode smoke
  python improve_model.py --mode search --team 5
  python improve_model.py --mode search --team 5 --quick
"""
import argparse
import csv
import json
import math
import os
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
from mnist_reader import load_mnist

ROOT = Path(__file__).resolve().parent
BASELINE_HIDDEN = [256, 256, 256]
DEFAULT_BASELINE_VAL = 0.8970
DEFAULT_BASELINE_TEST = 0.8941

# 구조, 학습률, 정규화, Dropout 등 총 여러 후보를 검증합니다.
STRUCTURES = [
    [256, 256, 256], [256, 256, 128], [256, 192, 128],
    [256, 128, 128], [256, 128, 64], [192, 128, 64],
    [320, 256, 128], [384, 256, 128], [384, 256, 256],
    [256, 256, 128, 64],
]
HYPERPARAMETERS = [
    (0.0010, 5e-7, 'constant'), (0.0015, 5e-7, 'constant'),
    (0.0020, 5e-7, 'constant'), (0.0025, 5e-7, 'constant'),
    (0.0030, 5e-7, 'constant'), (0.0035, 5e-7, 'constant'),
    (0.0025, 0.0, 'constant'), (0.0025, 1e-5, 'constant'),
    (0.0025, 5e-7, 'cosine'),
]

SCREEN_FIELDS = ['id', 'stage', 'hidden', 'lr', 'decay', 'dropout', 'batch_size',
                 'schedule', 'best_epoch', 'best_val', 'training_images', 'validation_images']
FINAL_FIELDS = ['id', 'stage', 'hidden', 'lr', 'decay', 'dropout', 'batch_size',
                'schedule', 'best_epoch', 'best_val', 'completed_epochs']


def args_parse():
    p = argparse.ArgumentParser(description='Fashion-MNIST validation-only search and safe upgrade')
    p.add_argument('--mode', choices=['search', 'smoke'], default='search')
    p.add_argument('--quick', action='store_true', help='빠른 점검용: 탐색 축소, 최종 성능 비교용 아님')
    p.add_argument('--team', type=int, default=5)
    p.add_argument('--data-dir', type=Path, default=None)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'Competition_Upgrade')
    p.add_argument('--baseline-dir', type=Path, default=ROOT / 'Competition')
    p.add_argument('--baseline-val', type=float, default=DEFAULT_BASELINE_VAL)
    p.add_argument('--baseline-test', type=float, default=DEFAULT_BASELINE_TEST)
    p.add_argument('--screen-train', type=int, default=12000)
    p.add_argument('--screen-val', type=int, default=2500)
    p.add_argument('--screen-epochs', type=int, default=3)
    p.add_argument('--final-epochs', type=int, default=25)
    p.add_argument('--top-k', type=int, default=3)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--no-promote', action='store_true', help='신규 모델이 좋아도 기존 모델은 교체하지 않음')
    return p.parse_args()


def data_directory(preferred):
    candidates = []
    if preferred:
        candidates.extend([preferred, preferred / 'data' / 'fashion'])
    for root in [ROOT, ROOT.parent, ROOT.parent.parent]:
        candidates.extend([root / 'fashion-mnist' / 'data' / 'fashion', root / 'data' / 'fashion'])
    names = ['train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
             't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz']
    for folder in candidates:
        if all((folder / name).is_file() for name in names):
            return folder
    raise FileNotFoundError('Fashion-MNIST 원본 gzip 데이터 4개가 없습니다. '
                            '이미 사용 중인 데이터 경로를 --data-dir에 지정하십시오. 자동 다운로드는 진행하지 않습니다.')


def load_train_validation(folder, seed):
    x, y = load_mnist(str(folder), kind='train')
    x = x.astype(np.float32) / 255.0
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(y))
    if len(y) != 60000:
        raise ValueError('공식 Fashion-MNIST 훈련 세트는 60000장이어야 합니다.')
    return x[indices[:50000]], y[indices[:50000]], x[indices[50000:]], y[indices[50000:]]


def batched_accuracy(model, data, labels, batch=512):
    correct = 0
    for start in range(0, len(labels), batch):
        scores = model.predict(data[start:start + batch], train_flg=False)
        guess = np.argmax(scores, axis=1)
        correct += int(np.count_nonzero(guess == labels[start:start + batch]))
    return correct / len(labels)


def new_network(config):
    return MultiLayerNetExtend(784, list(config['hidden']), 10,
                               activation='relu', weight_init_std='he',
                               weight_decay_lambda=config['decay'],
                               use_batchnorm=True, use_dropout=config['dropout'] > 0,
                               dropout_ration=config['dropout'])


def atomic_pickle(value, filename):
    filename.parent.mkdir(parents=True, exist_ok=True)
    tmp = filename.with_suffix('.writing')
    with tmp.open('wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, filename)


def train_once(config, train_x, train_y, val_x, val_y, epochs, seed,
               patience=0, destination=None, verbose=False):
    np.random.seed(seed)
    model = new_network(config)
    trainer = Trainer(model, train_x, train_y, val_x, val_y,
                      epochs=epochs, mini_batch_size=config['batch_size'],
                      optimizer='adam', optimizer_param={'lr': config['lr']},
                      evaluate_sample_num_per_epoch=128, verbose=False)
    best_val, best_epoch, best_model = -1., 0, None
    wait, prev_epoch = 0, 0
    histories = []
    for _ in range(trainer.max_iter):
        # cosine 사용 시 매 Epoch 초에 학습률을 갱신합니다.
        if trainer.current_iter % trainer.iter_per_epoch == 0 and config['schedule'] == 'cosine':
            step = trainer.current_iter // trainer.iter_per_epoch
            fraction = step / max(1, epochs - 1)
            trainer.optimizer.lr = config['lr'] * (0.20 + 0.80 * 0.5 * (1 + math.cos(math.pi * fraction)))
        loss = trainer.train_step()
        if trainer.current_epoch <= prev_epoch:
            continue
        prev_epoch = trainer.current_epoch
        score = batched_accuracy(model, val_x, val_y)
        histories.append([prev_epoch, float(loss), float(score)])
        if score > best_val:
            best_val, best_epoch = float(score), prev_epoch
            wait = 0
            best_model = model  # 저장 직전에 참조를 넘기되 즉시 직렬화
            if destination is not None:
                atomic_pickle(model, destination)
        else:
            wait += 1
        if verbose:
            print(f"   Epoch {prev_epoch:2d}/{epochs} | 검증 {score:.2%} | 최고 {best_val:.2%}", flush=True)
        if patience and wait >= patience:
            break
    if best_model is None:
        raise RuntimeError('학습 후 최고 검증 모델을 선택하지 못했습니다.')
    # 최종 단계는 저장된 최고 Epoch 파일을 다시 불러옵니다.
    if destination is not None:
        with destination.open('rb') as f:
            best_model = pickle.load(f)
    return {'best_val': best_val, 'best_epoch': best_epoch,
            'completed_epochs': prev_epoch, 'model': best_model, 'history': histories}


def candidate(hidden, lr=0.0025, decay=5e-7, dropout=0.2, batch=100, schedule='constant'):
    return {'hidden': list(hidden), 'lr': float(lr), 'decay': float(decay),
            'dropout': float(dropout), 'batch_size': int(batch), 'schedule': schedule}


def key(config):
    return json.dumps(config, sort_keys=True, ensure_ascii=False)


def csv_save(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def result_row(identifier, stage, config, result, training_size, validation_size, final=False):
    row = {'id': identifier, 'stage': stage, 'hidden': '-'.join(map(str, config['hidden'])),
           'lr': config['lr'], 'decay': config['decay'], 'dropout': config['dropout'],
           'batch_size': config['batch_size'], 'schedule': config['schedule'],
           'best_epoch': result['best_epoch'], 'best_val': result['best_val']}
    if final:
        row['completed_epochs'] = result['completed_epochs']
    else:
        row['training_images'] = training_size
        row['validation_images'] = validation_size
    return row


def main():
    args = args_parse()
    if not (0 <= args.baseline_val <= 1 and 0 <= args.baseline_test <= 1):
        raise ValueError('기준 정확도는 0과 1 사이 비율로 입력해야 합니다.')
    if args.team < 1 or args.final_epochs < 1 or args.screen_epochs < 1 or args.top_k < 1:
        raise ValueError('팀 번호, Epoch, top-k는 1 이상이어야 합니다.')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    if args.mode == 'smoke':
        print('[SMOKE] 가짜 데이터로 학습·저장 기능만 점검합니다. 이 정확도는 사용하면 안 됩니다.')
        rng = np.random.RandomState(77)
        xtr = rng.randn(70, 784).astype(np.float32)
        ytr = rng.randint(0, 10, 70)
        xva = rng.randn(30, 784).astype(np.float32)
        yva = rng.randint(0, 10, 30)
        conf = candidate([16, 12, 8], lr=.001, dropout=.1, batch=10)
        smoke_path = output / 'SMOKE_only.pkl'
        report = train_once(conf, xtr, ytr, xva, yva, 2, args.seed,
                            destination=smoke_path, verbose=True)
        with smoke_path.open('rb') as f:
            loaded = pickle.load(f)
        assert np.isfinite(loaded.predict(xva, train_flg=False)).all()
        print('[통과] 가짜 데이터 학습·저장·재로딩 성공:', smoke_path)
        return

    folder = data_directory(args.data_dir)
    xt, yt, xv, yv = load_train_validation(folder, args.seed)
    print(f'데이터: train {len(xt):,}장 / validation {len(xv):,}장 / test는 마지막 1회 평가', flush=True)
    print(f'기존 기준: 검증 {args.baseline_val:.2%}, 테스트 {args.baseline_test:.2%}', flush=True)

    if args.quick:
        print('[QUICK] 빠른 기능 확인 모드입니다. 전체 성능 순위 확정에 사용하지 마십시오.')
        structures = STRUCTURES[:4]
        hyperparameters = HYPERPARAMETERS[:4]
        train_limit, val_limit = min(args.screen_train, 4500), min(args.screen_val, 1200)
        screening_epochs = min(args.screen_epochs, 2)
        final_epochs = min(args.final_epochs, 8)
        top_k = min(args.top_k, 2)
    else:
        structures = STRUCTURES
        hyperparameters = HYPERPARAMETERS
        train_limit, val_limit = args.screen_train, args.screen_val
        screening_epochs, final_epochs, top_k = args.screen_epochs, args.final_epochs, args.top_k

    xs, ys = xt[:train_limit], yt[:train_limit]
    vs, ts = xv[:val_limit], yv[:val_limit]
    if len(xs) < 100 or len(vs) < 100:
        raise ValueError('탐색 데이터가 부족합니다.')

    screen_rows, ranked = [], []
    seen = set()
    def run_screen(config, stage):
        label = f'S{len(screen_rows) + 1:02d}'
        identity = key(config)
        if identity in seen:
            return
        seen.add(identity)
        print(f'[{label} / {stage}] 은닉층 {config["hidden"]}, lr={config["lr"]}, '
              f'decay={config["decay"]}, dropout={config["dropout"]}, '
              f'schedule={config["schedule"]}', flush=True)
        result = train_once(config, xs, ys, vs, ts, screening_epochs, args.seed)
        row = result_row(label, stage, config, result, len(xs), len(vs))
        screen_rows.append(row)
        ranked.append((result['best_val'], config, label))
        csv_save(output / 'screen_results.csv', SCREEN_FIELDS, screen_rows)
        print(f'  → 검증 {result["best_val"]:.2%} (Epoch {result["best_epoch"]})', flush=True)

    print('\n[1] 은닉층 구조 탐색', flush=True)
    for hidden in structures:
        run_screen(candidate(hidden), 'structure')
    structure_top = sorted([x for x in ranked if x[2].startswith('S')], key=lambda x: x[0], reverse=True)
    # 첫 단계에서 구조를 고른 뒤 해당 구조에 학습률·정규화 후보를 적용합니다.
    best_structures = [s[1]['hidden'] for s in structure_top[:2]]

    print('\n[2] Adam 학습률/가중치 감소/스케줄 탐색', flush=True)
    for hidden in best_structures:
        for lr, decay, sched in hyperparameters:
            run_screen(candidate(hidden, lr, decay, .2, 100, sched), 'hyper')

    selected = max(ranked, key=lambda row: row[0])[1]
    print('\n[3] Dropout / 배치 크기 탐색', flush=True)
    for dropout, batch in [(0.0,100),(.1,100),(.3,100),(.2,64),(.2,128)]:
        if args.quick and dropout not in (0.1, 0.3):
            continue
        run_screen(candidate(selected['hidden'], selected['lr'], selected['decay'],
                             dropout, batch, selected['schedule']), 'regularization')

    ranked = sorted(ranked, key=lambda x: x[0], reverse=True)
    finals = []
    # 스크리닝 1위만 믿지 않고 높은 순위 후보들을 전체 데이터에서 다시 학습합니다.
    for _, config, label in ranked:
        if key(config) not in {key(v[1]) for v in finals}:
            finals.append((label, config))
        if len(finals) >= top_k:
            break
    base_conf = candidate(BASELINE_HIDDEN)
    if not any(key(conf) == key(base_conf) for _, conf in finals):
        finals.append(('BASELINE_RECHECK', base_conf))
    print(f'\n[4] 전체 학습 데이터 {len(xt):,}장으로 후보 {len(finals)}개 최종 학습', flush=True)

    final_rows = []
    final_winner = None
    final_score = -1.0
    for i, (label, conf) in enumerate(finals, 1):
        outfile = output / 'candidates' / f'candidate_{i:02d}.pkl'
        print(f'[최종 {i}/{len(finals)}] {label} {conf}', flush=True)
        res = train_once(conf, xt, yt, xv, yv, final_epochs, args.seed,
                         patience=args.patience, destination=outfile, verbose=True)
        final_rows.append(result_row(label, 'full', conf, res, len(xt), len(xv), final=True))
        csv_save(output / 'final_results.csv', FINAL_FIELDS, final_rows)
        if res['best_val'] > final_score:
            final_score = res['best_val']
            final_winner = (conf, outfile, res['best_epoch'])
        print(f'  -> 최고 검증 {res["best_val"]:.2%} / Epoch {res["best_epoch"]}', flush=True)

    if final_winner is None:
        raise RuntimeError('최종 모델이 없습니다.')
    best_conf, best_path, best_epoch = final_winner
    outcome = {'baseline_val': args.baseline_val, 'baseline_test': args.baseline_test,
               'best_val': final_score, 'best_epoch': best_epoch, 'best_config': best_conf,
               'screen_trials': len(screen_rows), 'full_trials': len(finals),
               'test_accuracy': None, 'promoted': False, 'official_competition_verified': False}
    print('\n[최종 비교] 기존 검증 {:.2%} / 신규 최고 검증 {:.2%}'.format(args.baseline_val, final_score), flush=True)
    if final_score <= args.baseline_val:
        print(f'검증 정확도가 기존 {args.baseline_val:.2%}를 넘지 않았습니다. 기존 Competition 모델을 유지합니다.', flush=True)
        outcome['decision'] = 'validation_not_improved'
    elif args.quick:
        print('빠른 기능 점검 결과이므로 기존 모델을 교체하거나 테스트하지 않습니다.', flush=True)
        outcome['decision'] = 'quick_mode_no_promotion'
    else:
        # 여러 모델 가운데 검증 기준으로 단 1개를 결정한 뒤 마지막에 테스트합니다.
        with best_path.open('rb') as f:
            best_net = pickle.load(f)
        x_test, y_test = load_mnist(str(folder), kind='t10k')
        x_test = x_test.astype(np.float32) / 255.0
        score = batched_accuracy(best_net, x_test, y_test)
        outcome['test_accuracy'] = float(score)
        print(f'테스트 데이터 최종 1회 평가: {score:.2%} (기존 {args.baseline_test:.2%})', flush=True)
        if score > args.baseline_test and not args.no_promote:
            baseline_dir = args.baseline_dir.resolve()
            if not (baseline_dir / 'network.pkl').exists():
                outcome['decision'] = 'baseline_missing_manual_review'
                print('기존 모델 파일이 없어 자동 교체하지 않습니다. 기존 Competition 경로를 확인하십시오.', flush=True)
            else:
                backup = ROOT / 'model_backups' / ('before_upgrade_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
                backup.mkdir(parents=True, exist_ok=True)
                for name in ['network.pkl', f'network_Team{args.team}.pkl', 'run_summary.json', 'final_history.csv']:
                    source = baseline_dir / name
                    if source.exists():
                        shutil.copy2(source, backup / name)
                shutil.copy2(best_path, baseline_dir / 'network.pkl')
                shutil.copy2(best_path, baseline_dir / f'network_Team{args.team}.pkl')
                outcome['promoted'] = True
                outcome['decision'] = 'promoted_both_metrics_improved'
                outcome['backup_dir'] = str(backup)
                print('검증·테스트 정확도가 모두 향상되어 기존 모델을 백업한 뒤 업그레이드를 적용했습니다.', flush=True)
        else:
            if score <= args.baseline_test:
                print('테스트 정확도가 향상되지 않았으므로 기존 모델을 유지합니다.', flush=True)
                outcome['decision'] = 'test_not_improved'
            else:
                print('--no-promote 옵션으로 기존 모델을 유지합니다.', flush=True)
                outcome['decision'] = 'promotion_disabled'

    (output / 'upgrade_summary.json').write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding='utf-8')
    if outcome['promoted']:
        (output / 'selected_model.pkl').write_bytes(best_path.read_bytes())
    print('\n실험 기록:', output, flush=True)
    print('검증 정확도 우선으로 선정하였으며, 테스트 데이터는 선정 후 한 번 평가했습니다.', flush=True)
    print('교수님 공식 Competition ZIP의 호환성은 별도 점검해야 합니다.', flush=True)


if __name__ == '__main__':
    main()

