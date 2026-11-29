"""Fashion-MNIST 3-stage deep hyperparameter search (NumPy + existing course modules).

Run on a machine that already has the Fashion-MNIST four gzip files:
    python deep_search.py --budget deep --promote

Do not use the test set to rank configurations. A single selected finalist gets one
held-out test evaluation. Optionally promote only when both old validation and
held-out test scores improve; do not repeat searches based on that test result.

Outputs are incremental and can resume on the same budget/seed/output directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pickle
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
from mnist_reader import load_mnist

HERE = Path(__file__).resolve().parent
BASELINE = {"hidden": [256, 256, 256], "lr": 0.0025, "decay": 5e-7,
            "dropout": 0.2, "batch": 100, "batchnorm": True, "schedule": "constant"}
STRUCTURES = [
    [128, 128], [256, 128], [256, 256],
    [128, 128, 128], [192, 192, 192], [256, 256, 256],
    [256, 256, 128], [256, 192, 128], [256, 128, 128], [256, 128, 64],
    [320, 256, 128], [384, 256, 128], [384, 256, 256],
    [384, 192, 96], [512, 256, 128], [512, 256, 256],
    [256, 256, 256, 128], [256, 256, 128, 64],
    [384, 256, 128, 64], [512, 256, 128, 64],
]
# A larger budget is deliberately split into successive, more expensive rounds.
BUDGET = {
    "standard": {"screen_n": 40, "screen_train": 7000, "screen_val": 2500,
                 "screen_epochs": 3, "medium_n": 8, "medium_train": 22000,
                 "medium_val": 6000, "medium_epochs": 8, "full_n": 3,
                 "full_epochs": 28, "patience": 8},
    "deep": {"screen_n": 120, "screen_train": 12000, "screen_val": 3000,
             "screen_epochs": 3, "medium_n": 18, "medium_train": 32000,
             "medium_val": 7500, "medium_epochs": 10, "full_n": 5,
             "full_epochs": 35, "patience": 10},
}
COLUMNS = ["id", "stage", "hidden", "lr", "decay", "dropout", "batch",
           "batchnorm", "schedule", "train_size", "val_size", "max_epochs",
           "best_epoch", "completed_epochs", "best_val", "seconds", "status", "error", "config_json"]


def options():
    p = argparse.ArgumentParser(description="Fashion-MNIST 다단계 자동 성능 탐색")
    p.add_argument("--mode", choices=["search", "smoke"], default="search")
    p.add_argument("--budget", choices=list(BUDGET), default="standard",
                   help="deep은 총 120+18+5회 후보 학습을 계획합니다")
    p.add_argument("--team", type=int, default=5)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--baseline-dir", type=Path, default=HERE / "Competition")
    p.add_argument("--baseline-val", type=float, default=0.8970)
    p.add_argument("--baseline-test", type=float, default=0.8941)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--promote", action="store_true",
                   help="검증 및 최종 테스트 수치가 기준보다 모두 높을 때 백업 후 Competition 파일 교체")
    p.add_argument("--fresh", action="store_true", help="기존 탐색 CSV를 사용하지 않고 다시 실행")
    return p.parse_args()


def locate_dataset(preferred):
    dirs = []
    if preferred:
        dirs += [preferred, preferred / "data" / "fashion"]
    for base in (HERE, HERE.parent, HERE.parent.parent):
        dirs += [base / "fashion-mnist" / "data" / "fashion", base / "data" / "fashion"]
    required = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
    for folder in dirs:
        if all((folder / name).is_file() for name in required):
            return folder
    raise FileNotFoundError("Fashion-MNIST gzip 파일 4개를 찾지 못했습니다. "
                            "--data-dir로 기존 fashion-mnist/data/fashion 폴더를 지정하십시오. "
                            "인터넷 다운로드나 설치는 실행하지 않습니다.")


def load_training(folder, seed):
    x, y = load_mnist(str(folder), kind="train")
    if x.shape != (60000, 784) or y.shape != (60000,):
        raise ValueError("공식 Fashion-MNIST 학습 데이터 60,000장이 필요합니다.")
    rng = np.random.RandomState(seed)
    indices = rng.permutation(60000)
    x = x.astype(np.float32) / 255.0
    return x[indices[:50000]], y[indices[:50000]], x[indices[50000:]], y[indices[50000:]]


def batched_accuracy(net, x, y, batch=512):
    correct = 0
    for start in range(0, len(y), batch):
        pred = np.argmax(net.predict(x[start:start+batch], train_flg=False), axis=1)
        correct += int(np.sum(pred == y[start:start+batch]))
    return correct / len(y)


def config_id(config, stage, n_train, n_val, epochs, seed):
    encoded = json.dumps([stage, config, n_train, n_val, epochs, seed], sort_keys=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12]


def make_config(hidden, lr, decay, dropout, batch, batchnorm, schedule):
    return {"hidden": list(hidden), "lr": float(lr), "decay": float(decay),
            "dropout": float(dropout), "batch": int(batch),
            "batchnorm": bool(batchnorm), "schedule": str(schedule)}


def make_candidates(count, seed):
    # Always include interpretable controls and the current baseline.
    controls = [dict(BASELINE)]
    for hidden in STRUCTURES:
        controls.append(make_config(hidden, .0025, 5e-7, .2, 100, True, "constant"))
    for lr in [.0008, .001, .0015, .002, .003, .004, .005]:
        controls.append(make_config([256, 256, 256], lr, 5e-7, .2, 100, True, "constant"))
    for dropout in [0.0, 0.1, 0.3, 0.4]:
        controls.append(make_config([256, 256, 256], .0025, 5e-7, dropout, 100, True, "constant"))
    for sched in ["cosine", "step"]:
        controls.append(make_config([256, 256, 256], .0025, 5e-7, .2, 100, True, sched))
    for batch in [64, 128, 256]:
        controls.append(make_config([256, 256, 256], .0025, 5e-7, .2, batch, True, "constant"))
    controls.append(make_config([256, 256, 256], .0025, 5e-7, .2, 100, False, "constant"))
    rng = random.Random(seed + 500)
    seen, result = set(), []

    def add(c):
        label = json.dumps(c, sort_keys=True)
        if label not in seen:
            seen.add(label)
            result.append(c)

    for candidate in controls:
        add(candidate)
    wd_options = [0, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4]
    while len(result) < count:
        hidden = rng.choice(STRUCTURES)
        lr = 10 ** rng.uniform(-3.35, -2.25)
        decay = rng.choice(wd_options)
        dropout = rng.choice([0, .1, .15, .2, .25, .3, .35, .4])
        batch = rng.choice([64, 100, 128, 160, 256])
        bn = rng.choices([True, False], weights=[9,1])[0]
        sched = rng.choice(["constant", "constant", "cosine", "step"])
        add(make_config(hidden, lr, decay, dropout, batch, bn, sched))
    return result[:count]


def network(config):
    return MultiLayerNetExtend(784, config["hidden"], 10,
                               weight_init_std="he", activation="relu",
                               weight_decay_lambda=config["decay"],
                               use_dropout=config["dropout"] > 0,
                               dropout_ration=config["dropout"],
                               use_batchnorm=config["batchnorm"])


def atomic_save(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".writing")
    with temp.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp, path)


def run_one(config, xtrain, ytrain, xval, yval, epochs, patience, seed, model_path=None, verbose=False):
    np.random.seed(seed)
    net = network(config)
    trainer = Trainer(net, xtrain, ytrain, xval, yval,
                      epochs=epochs, mini_batch_size=config["batch"],
                      optimizer="adam", optimizer_param={"lr": config["lr"]},
                      evaluate_sample_num_per_epoch=128, verbose=False)
    best_score = -1.0
    best_epoch = 0
    not_improved = 0
    last_epoch = 0
    for _ in range(trainer.max_iter):
        # Change LR at the start of each epoch, without any new dependencies.
        if trainer.current_iter % trainer.iter_per_epoch == 0:
            epoch_index = trainer.current_iter // trainer.iter_per_epoch
            frac = epoch_index / max(epochs - 1, 1)
            if config["schedule"] == "cosine":
                factor = 0.15 + .85 * .5 * (1 + math.cos(math.pi * frac))
            elif config["schedule"] == "step":
                factor = .3 ** (epoch_index // max(1, epochs // 3))
            else:
                factor = 1.0
            trainer.optimizer.lr = config["lr"] * factor
        trainer.train_step()
        if trainer.current_epoch <= last_epoch:
            continue
        last_epoch = trainer.current_epoch
        score = batched_accuracy(net, xval, yval)
        if score > best_score:
            best_score, best_epoch = float(score), last_epoch
            not_improved = 0
            if model_path is not None:
                atomic_save(net, model_path)
        else:
            not_improved += 1
        if verbose:
            print(f"    Epoch {last_epoch:2d}/{epochs} | val={score:.2%} | best={best_score:.2%}", flush=True)
        if patience and not_improved >= patience:
            break
    if model_path is not None and not model_path.exists():
        raise RuntimeError(f"최고 Epoch 모델 파일을 생성하지 못했습니다: {model_path}")
    return {"best_val": best_score, "best_epoch": best_epoch,
            "completed_epochs": last_epoch}


def read_csv(path):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def choose_diverse(rows, n):
    """Prioritize validation accuracy without filling a round with one architecture."""
    ranked = sorted((r for r in rows if r["status"] == "ok"),
                    key=lambda r: float(r["best_val"]), reverse=True)
    selected, count_per_hidden = [], {}
    for r in ranked:
        if count_per_hidden.get(r["hidden"], 0) >= 3:
            continue
        selected.append(r)
        count_per_hidden[r["hidden"]] = count_per_hidden.get(r["hidden"], 0) + 1
        if len(selected) >= n:
            break
    if len(selected) < n:
        for r in ranked:
            if r not in selected:
                selected.append(r)
            if len(selected) >= n:
                break
    return selected


def stage_run(stage, configs, xtr, ytr, xva, yva, epochs, patience, output, seed,
              checkpoint=False, fresh=False):
    csv_path = output / f"{stage}_results.csv"
    saved_rows = [] if fresh else read_csv(csv_path)
    cache = {r["id"]: r for r in saved_rows}
    rows = []
    for i, config in enumerate(configs, 1):
        cid = config_id(config, stage, len(xtr), len(xva), epochs, seed)
        model_file = output / "candidates" / f"{cid}.pkl" if checkpoint else None
        prior = cache.get(cid)
        if prior and prior["status"] == "ok" and (not checkpoint or model_file.is_file()):
            print(f"[{stage} {i:03d}/{len(configs):03d}] 재사용: {cid}  {float(prior['best_val']):.2%}", flush=True)
            rows.append(prior)
            continue
        print(f"[{stage} {i:03d}/{len(configs):03d}] {cid} | {config}", flush=True)
        start = time.monotonic()
        try:
            stats = run_one(config, xtr, ytr, xva, yva, epochs,
                            patience, seed, model_path=model_file,
                            verbose=checkpoint)
            status = "ok"
            error = ""
        except Exception as exc:
            status = "error"
            error = f"{type(exc).__name__}: {exc}"[:240]
            stats = {"best_val": "", "best_epoch": "", "completed_epochs": ""}
            print(f"    [오류] {error}", flush=True)
        row = dict(id=cid, stage=stage, hidden="-".join(map(str,config["hidden"])),
                   lr=config["lr"], decay=config["decay"], dropout=config["dropout"],
                   batch=config["batch"], batchnorm=config["batchnorm"], schedule=config["schedule"],
                   train_size=len(xtr), val_size=len(xva), max_epochs=epochs,
                   seconds=round(time.monotonic()-start, 1), status=status, error=error,
                   config_json=json.dumps(config, ensure_ascii=False, sort_keys=True), **stats)
        rows.append(row)
        save_csv(csv_path, rows)
        if status == "ok":
            print(f"    최고 검증 정확도 {float(row['best_val']):.2%} | Epoch {row['best_epoch']} | {row['seconds']}초", flush=True)
    save_csv(csv_path, rows)
    if not any(r["status"] == "ok" for r in rows):
        raise RuntimeError(f"{stage}에 성공한 실험이 없습니다. {csv_path} 확인 바랍니다.")
    return rows


def baseline_validation(path, xva, yva):
    if not path.is_file():
        print("[기준] 기존 PKL 파일이 없어서 정확도는 이전 학습 로그의 기록을 사용합니다.", flush=True)
        return None
    with path.open("rb") as f:
        old = pickle.load(f)
    score = batched_accuracy(old, xva, yva)
    print(f"[기준] 기존 network.pkl의 검증 정확도 재측정: {score:.2%}", flush=True)
    return score


def try_promote(args, winner_path, old_val, new_val, test_score):
    base = args.baseline_dir.resolve()
    old_file = base / "network.pkl"
    if old_val is None or not old_file.is_file():
        return False, "기준 모델 파일이 없어서 자동 교체하지 않았습니다."
    if new_val <= old_val or test_score <= args.baseline_test:
        return False, "기준 검증·테스트 정확도를 모두 넘지 못하여 기존 모델을 유지했습니다."
    if not args.promote:
        return False, "두 정확도가 개선되었으나 --promote 옵션이 없어 기존 모델을 유지했습니다."
    backup = HERE / "model_backups" / datetime.now().strftime("pre_deep_search_%Y%m%d_%H%M%S")
    backup.mkdir(parents=True, exist_ok=False)
    for name in ("network.pkl", f"network_Team{args.team}.pkl", "run_summary.json", "final_history.csv"):
        if (base / name).is_file():
            shutil.copy2(base / name, backup / name)
    base.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner_path, base / "network.pkl")
    shutil.copy2(winner_path, base / f"network_Team{args.team}.pkl")
    return True, f"개선 모델을 적용하였습니다. 이전 파일 보관: {backup}"


def smoke(args):
    print("[SMOKE] 인공 데이터로 인터페이스만 확인합니다. 정확도는 의미가 없습니다.")
    rng = np.random.RandomState(77)
    xt = rng.standard_normal((80,784)).astype(np.float32)
    yt = rng.randint(0,10,size=len(xt))
    xv = rng.standard_normal((32,784)).astype(np.float32)
    yv = rng.randint(0,10,size=len(xv))
    conf = make_config([12,8,6],.001,0,.1,16,True,"cosine")
    path = (args.output_dir or HERE / "Competition_DeepSearch_SMOKE") / "smoke.pkl"
    stats = run_one(conf,xt,yt,xv,yv,2,0,args.seed,path,True)
    with path.open("rb") as f:
        loaded = pickle.load(f)
    assert loaded.predict(xv, train_flg=False).shape == (len(xv),10)
    assert np.isfinite(batched_accuracy(loaded,xv,yv))
    print("[통과] 학습·검증·모델 저장·재로딩:", path, stats)


def main():
    args = options()
    if args.mode == "smoke":
        smoke(args)
        return
    if args.team < 1 or not (0 <= args.baseline_val <= 1 and 0 <= args.baseline_test <= 1):
        raise ValueError("팀 번호와 정확도 범위를 확인하십시오.")
    p = BUDGET[args.budget]
    out = (args.output_dir or HERE / "Competition_DeepSearch" / args.budget).resolve()
    out.mkdir(parents=True, exist_ok=True)
    folder = locate_dataset(args.data_dir)
    xt, yt, xv, yv = load_training(folder, args.seed)
    print(f"[DATA] 학습 {len(xt):,} / 검증 {len(xv):,} / 테스트는 모델 선정 후 1회", flush=True)
    old_val = baseline_validation(args.baseline_dir / "network.pkl", xv, yv)
    reference = old_val if old_val is not None else args.baseline_val
    print(f"[기준] 검증 {reference:.2%} / 테스트 {args.baseline_test:.2%}", flush=True)
    print(f"[탐색] {args.budget}: 화면상 후보 {p['screen_n']}, 중간 후보 {p['medium_n']}, 전체 재학습 {p['full_n']}", flush=True)

    configurations = make_candidates(p["screen_n"], args.seed)
    a = stage_run("A_screen", configurations,
                  xt[:p["screen_train"]], yt[:p["screen_train"]],
                  xv[:p["screen_val"]], yv[:p["screen_val"]],
                  p["screen_epochs"], 0, out, args.seed, fresh=args.fresh)

    shortlist = choose_diverse(a, p["medium_n"])
    medium_configs = [json.loads(r["config_json"]) for r in shortlist]
    b = stage_run("B_medium", medium_configs,
                  xt[:p["medium_train"]], yt[:p["medium_train"]],
                  xv[:p["medium_val"]], yv[:p["medium_val"]],
                  p["medium_epochs"], 4, out, args.seed, fresh=args.fresh)

    finalists = choose_diverse(b, p["full_n"])
    final_configs = [json.loads(r["config_json"]) for r in finalists]
    c = stage_run("C_full", final_configs, xt, yt, xv, yv,
                  p["full_epochs"], p["patience"], out, args.seed,
                  checkpoint=True, fresh=args.fresh)
    winner = max((r for r in c if r["status"] == "ok"), key=lambda r: float(r["best_val"]))
    new_val = float(winner["best_val"])
    best_model = out / "candidates" / (winner["id"] + ".pkl")
    result = {"budget": args.budget, "seed": args.seed,
              "screen_completed": sum(r['status']=='ok' for r in a),
              "medium_completed": sum(r['status']=='ok' for r in b),
              "full_completed": sum(r['status']=='ok' for r in c),
              "baseline_validation": reference, "baseline_test_recorded": args.baseline_test,
              "best_validation": new_val, "best_config": json.loads(winner['config_json']),
              "best_epoch": int(winner["best_epoch"]), "model_file": str(best_model),
              "test_accuracy": None, "promoted": False,
              "official_competition_verified": False}
    print("\n========== 전체 탐색 완료 ==========", flush=True)
    print(f"기준 검증: {reference:.2%} / 새 최고 검증: {new_val:.2%}", flush=True)
    print("최고 설정:", result["best_config"], flush=True)

    if new_val > reference:
        # Test set is opened only after final validation winner has been chosen.
        test_x, test_y = load_mnist(str(folder), kind="t10k")
        test_x = test_x.astype(np.float32) / 255.0
        with best_model.open("rb") as f:
            selected_net = pickle.load(f)
        final_test = batched_accuracy(selected_net,test_x,test_y)
        result["test_accuracy"] = final_test
        print(f"최종 선택 모델의 테스트 정확도: {final_test:.2%} (기준 {args.baseline_test:.2%})",flush=True)
        promoted, message = try_promote(args,best_model,old_val,new_val,final_test)
        result["promoted"] = promoted
        print(message, flush=True)
        result["decision"] = message
    else:
        result["decision"] = "검증 정확도가 기준 기록을 넘지 않아 기존 모델을 유지했습니다. 테스트를 사용하지 않았습니다."
        print(result["decision"], flush=True)
    (out / "best_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("실험 CSV/최고 후보 모델/요약 위치:", out, flush=True)
    print("주의: 테스트 결과를 보고 다시 탐색 조건을 바꾸면 독립 테스트의 의미가 약해집니다.",flush=True)
    print("교수님 Competition 프로그램에서의 호환성은 별도로 검증해야 합니다.",flush=True)


if __name__ == "__main__":
    main()