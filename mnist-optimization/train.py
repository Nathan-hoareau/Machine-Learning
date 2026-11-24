import time
import torch
import torch.nn as nn
import argparse
import statistics

from src.config import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED,
    BASELINE_PARAMS,
    EVAL_EVERY,
    N_SEEDS,
    TARGET_ACC
)
from src.data_loader import load_data
from src.engine import fit_until_target
from src.evaluation import time_inference
from src.model import MNISTModel
from src.results import save_results
from src.utils import sync

def warmup(fused=False) -> None:
    m = MNISTModel().to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), fused=fused)
    x = torch.randn(BATCH_SIZE, 1, 28, 28, device=DEVICE)
    y = torch.randint(0, 10, (BATCH_SIZE,), device=DEVICE)
    for _ in range(20):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    sync(DEVICE)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="baseline")
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--data-on-gpu", action="store_true")
    parser.add_argument("--no-item", action="store_true")
    parser.add_argument("--fused-adam", action="store_true")
    args = parser.parse_args()

    print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
    t0 = time.perf_counter()
    x_train, y_train, x_val, y_val, x_test, y_test = load_data()
    t_load = time.perf_counter() - t0

    warmup(args.fused_adam)
    if args.data_on_gpu:
        sync(DEVICE)
        t1 = time.perf_counter()
        x_train, y_train = x_train.to(DEVICE), y_train.to(DEVICE)
        x_val, y_val = x_val.to(DEVICE), y_val.to(DEVICE)
        x_test, y_test = x_test.to(DEVICE), y_test.to(DEVICE)
        sync(DEVICE)
        t_load += time.perf_counter() - t1

    runs = []
    for k in range(args.seeds):
        torch.manual_seed(RANDOM_SEED + k)
        model = MNISTModel().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=args.fused_adam)

        res = fit_until_target(model, x_train, y_train, x_val, y_val, criterion, optimizer,
                               DEVICE, BATCH_SIZE, TARGET_ACC, EVAL_EVERY, EPOCHS,
                               sync_loss=not args.no_item)
        _, test_acc, t_inf = time_inference(model, x_test, y_test, DEVICE)
        res.update(test_acc=test_acc, t_inf=t_inf)
        runs.append(res)
        print(f"seed {k}: reached={res['reached']} | t_train={res['t_train']:.2f} s | "
              f"{res['steps']} steps ({res['epochs']:.2f} epochs) | "
              f"val acc={res['val_acc']:.4f} | test acc={test_acc:.4f} | inference={t_inf*1e3:.1f} ms")

    med = lambda key: statistics.median(r[key] for r in runs)
    t_train_med = med("t_train")
    std = statistics.stdev(r["t_train"] for r in runs) if len(runs) > 1 else 0.0

    print(f"\nMEDIAN over {len(runs)} seeds")
    print(f"data loading : {t_load:.2f} s")
    print(f"time to {TARGET_ACC} (val) : {t_train_med:.2f} s (std {std:.2f} s)")
    print(f"total        : {t_load + t_train_med:.2f} s")

    save_results(
        experiment=args.experiment,
        params={**BASELINE_PARAMS, "n_seeds": len(runs),
                "data_on_gpu": args.data_on_gpu, "sync_loss": not args.no_item,
                "fused_adam": args.fused_adam},
        metrics={
            "reached_all": all(r["reached"] for r in runs),
            "test_accuracy": med("test_acc"),
            "val_accuracy": med("val_acc"),
            "steps": med("steps"),
            "epochs_to_target": med("epochs"),
            "t_load_s": t_load,
            "t_train_s": t_train_med,
            "t_train_std_s": std,
            "t_total_s": t_load + t_train_med,
            "t_inference_10k_ms": med("t_inf") * 1e3,
        },
    )

if __name__ == "__main__":
    main()
