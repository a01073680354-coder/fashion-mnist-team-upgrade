"""9~13주차 수업 개념을 비교하는 독립 실험; 기존 Competition 모델은 수정하지 않음."""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common.multi_layer_net_extend import MultiLayerNetExtend
from common.trainer import Trainer
from deep_search import locate_dataset, load_training

HERE = Path(__file__).resolve().parent


def arguments():
    p = argparse.ArgumentParser(description="Fashion-MNIST 강의 내용 비교 실험")
    p.add_argument("--mode", choices=["smoke", "all", "optimizers", "initialization", "refine"], default="smoke")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=HERE / "Lecture_Experiments")
    p.add_argument("--train-limit", type=int, default=12000)
    p.add_argument("--val-limit", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--refine-count", type=int, default=8)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


# 가짜 이미지는 실행 점검용이며 Fashion-MNIST 성능으로 보고하지 않는다.
def smoke_dataset(seed):
    rng = np.random.RandomState(seed)
    centers = rng.normal(0.5, 0.15, (10, 784)).astype(np.float32)
    centers = np.clip(centers, 0, 1)
    labels = rng.randint(0, 10, size=240)
    x = np.clip(centers[labels] + rng.normal(0, 0.12, (240, 784)), 0, 1).astype(np.float32)
    return x[:180], labels[:180], x[180:], labels[180:]


# 동일 데이터·시드로 Optimizer와 초기화를 비교하고 검증 정확도를 기록한다.
def measure(config, x_train, y_train, x_val, y_val, epochs, seed):
    np.random.seed(seed)
    network = MultiLayerNetExtend(
        input_size=784, hidden_size_list=config["hidden"], output_size=10,
        activation="relu", weight_init_std=config["initialization"],
        weight_decay_lambda=config["weight_decay"],
        use_batchnorm=config["batchnorm"], use_dropout=config["dropout"] > 0,
        dropout_ration=config["dropout"])
    trainer = Trainer(
        network, x_train, y_train, x_val, y_val,
        epochs=epochs, mini_batch_size=config["batch_size"],
        optimizer=config["optimizer"], optimizer_param={"lr": config["lr"]},
        verbose=False)
    history = []
    for epoch in range(1, epochs + 1):
        for _ in range(trainer.iter_per_epoch):
            trainer.train_step()
        train_acc = float(network.accuracy(x_train[:min(len(x_train), 1000)], y_train[:min(len(y_train), 1000)]))
        val_acc = float(network.accuracy(x_val, y_val))
        history.append({"epoch": epoch, "train_accuracy": train_acc, "validation_accuracy": val_acc})
    best = max(history, key=lambda row: row["validation_accuracy"])
    return {"config": config, "best_epoch": best["epoch"], "best_validation": best["validation_accuracy"], "history": history}


def candidate(hidden, optimizer="adam", lr=0.0025, initialization="he", weight_decay=5e-7,
              dropout=0.2, batchnorm=True, batch_size=100):
    return {"hidden": list(hidden), "optimizer": optimizer, "lr": float(lr),
            "initialization": initialization, "weight_decay": float(weight_decay),
            "dropout": float(dropout), "batchnorm": bool(batchnorm), "batch_size": int(batch_size)}


def run_group(group, configs, data, epochs, seed, results, histories):
    for index, config in enumerate(configs, 1):
        report = measure(config, *data, epochs, seed)
        report["group"] = group
        report["candidate"] = index
        results.append({k: v for k, v in report.items() if k != "history"})
        for point in report["history"]:
            histories.append({"group": group, "candidate": index, **point})
        print(f"[{group} {index}/{len(configs)}] 최고 검증 {report['best_validation']:.2%} "
              f"(Epoch {report['best_epoch']}) | {config}", flush=True)
    return sorted(results[-len(configs):], key=lambda r: r["best_validation"], reverse=True)


# 넓은 학습률·가중치 감소·Dropout 범위를 대상으로 후보를 생성한다.
def coarse_candidates(count, hidden, seed):
    rng = random.Random(seed + 900)
    configs = [candidate(hidden)]
    for _ in range(count - 1):
        configs.append(candidate(
            hidden, lr=10 ** rng.uniform(math.log10(0.0004), math.log10(0.005)),
            weight_decay=rng.choice([0, 1e-7, 5e-7, 1e-6, 1e-5, 1e-4]),
            dropout=rng.choice([0, 0.1, 0.2, 0.3])))
    return configs


# 첫 단계에서 검증 성능이 좋은 후보 주변으로 범위를 좁혀 다시 탐색한다.
def nearby_candidates(best, count, seed):
    rng = random.Random(seed + 901)
    configs = [dict(best)]
    for _ in range(count - 1):
        wd = best["weight_decay"]
        if wd == 0:
            wd = rng.choice([0, 1e-7, 5e-7, 1e-6])
        else:
            wd *= 10 ** rng.uniform(-0.6, 0.6)
        configs.append(candidate(
            best["hidden"], lr=min(0.01, max(0.0001, best["lr"] * 10 ** rng.uniform(-0.25, 0.25))),
            weight_decay=wd,
            dropout=round(min(0.5, max(0, best["dropout"] + rng.uniform(-0.1, 0.1))), 3)))
    return configs


def save_outputs(folder, results, histories, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "epoch_history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "candidate", "epoch", "train_accuracy", "validation_accuracy"])
        writer.writeheader()
        writer.writerows(histories)
    with (folder / "experiment_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["group", "candidate", "best_epoch", "best_validation", "optimizer", "initialization", "lr", "weight_decay", "dropout", "batchnorm", "batch_size", "hidden"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: (json.dumps(r["config"][k], ensure_ascii=False) if k == "hidden" else r["config"][k])
                             if k in r["config"] else r.get(k) for k in fields})
    with (folder / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"smoke_synthetic_data": smoke, "full_competition_retrained": False,
                   "official_test_evaluated": False, "results": results}, f, indent=2, ensure_ascii=False)
    for group in ("optimizers", "initialization"):
        records = [r for r in results if r["group"] == group]
        if not records:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for r in records:
            label = r["config"]["optimizer"] if group == "optimizers" else r["config"]["initialization"]
            points = [h for h in histories if h["group"] == group and h["candidate"] == r["candidate"]]
            ax.plot([h["epoch"] for h in points], [100 * h["validation_accuracy"] for h in points], label=label)
        ax.set(xlabel="Epoch", ylabel="Validation accuracy (%)", title=group)
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / f"{group}_validation.png", dpi=140)
        plt.close(fig)


# 실제 비교는 --mode all, 단순 기능 점검은 기본값 --mode smoke로 실행한다.
def main():
    args = arguments()
    if min(args.epochs, args.train_limit, args.val_limit, args.refine_count) < 1:
        raise ValueError("학습·검증 수, Epoch 및 후보 수는 1 이상이어야 합니다.")
    smoke = args.mode == "smoke"
    data = smoke_dataset(args.seed) if smoke else load_training(locate_dataset(args.data_dir), args.seed)
    if smoke:
        epochs, count, hidden = 2, 3, [24, 16]
        data = data[0], data[1], data[2], data[3]
    else:
        epochs, count, hidden = args.epochs, args.refine_count, [256, 256, 256]
        data = data[0][:args.train_limit], data[1][:args.train_limit], data[2][:args.val_limit], data[3][:args.val_limit]
    results, histories = [], []
    modes = ["optimizers", "initialization", "refine"] if args.mode in ("all", "smoke") else [args.mode]
    if "optimizers" in modes:
        run_group("optimizers", [candidate(hidden, optimizer=name, lr=0.0025) for name in ("sgd", "momentum", "adagrad", "adam")], data, epochs, args.seed, results, histories)
    if "initialization" in modes:
        run_group("initialization", [candidate(hidden, initialization=init, dropout=0, batchnorm=False) for init in ("xavier", "he")], data, epochs, args.seed, results, histories)
    if "refine" in modes:
        ranked = run_group("refine_coarse", coarse_candidates(count, hidden, args.seed), data, epochs, args.seed, results, histories)
        run_group("refine_nearby", nearby_candidates(ranked[0]["config"], count, args.seed), data, epochs, args.seed, results, histories)
    output = (args.output_dir / "SMOKE" if smoke else args.output_dir / "REAL").resolve()
    save_outputs(output, results, histories, smoke)
    print("결과 저장:", output)
    if smoke:
        print("주의: 가짜 데이터로 실행 구조만 확인했습니다. Fashion-MNIST 실험 결과가 아닙니다.")
    print("기존 Competition PKL과 143회 심층 탐색 결과는 변경하지 않았습니다.")


if __name__ == "__main__":
    main()
