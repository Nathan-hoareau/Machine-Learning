import time
import torch
import torch.nn as nn
import statistics
from dataclasses import asdict

from src.config import DEVICE, Config, parse_config
from src.data_loader import load_data
from src.engine import fit_until_target
from src.evaluation import time_inference
from src.model import MNISTModel
from src.results import save_results
from src.utils import sync

def warmup(cfg: Config) -> None:
    m = MNISTModel().to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), fused=cfg.fused_adam)
    x = torch.randn(cfg.batch_size, 1, 28, 28, device=DEVICE)
    y = torch.randint(0, 10, (cfg.batch_size,), device=DEVICE)
    for _ in range(20):
        opt.zero_grad()
        nn.functional.cross_entropy(m(x), y).backward()
        opt.step()
    sync(DEVICE)

def run(cfg: Config):
    print(f"\n=== {cfg.experiment} | batch {cfg.batch_size} | lr {cfg.lr:g} | device {DEVICE}")

    sync(DEVICE)
    t0 = time.perf_counter()
    x_train, y_train, x_val, y_val, x_test, y_test = load_data(cfg.val_size, as_uint8=cfg.uint8_load)
    t_load = time.perf_counter() - t0

    warmup(cfg)

    sync(DEVICE)
    t1 = time.perf_counter()
    if cfg.data_on_gpu:
        x_train, y_train = x_train.to(DEVICE), y_train.to(DEVICE)
        x_val, y_val = x_val.to(DEVICE), y_val.to(DEVICE)
        x_test, y_test = x_test.to(DEVICE), y_test.to(DEVICE)
    if cfg.uint8_load:  # conversion en float32 là où sont les données
        x_train, x_val, x_test = (x.float().div_(255) for x in (x_train, x_val, x_test))
    sync(DEVICE)
    t_load += time.perf_counter() - t1

    eval_every = max(1, round(cfg.eval_every_samples / cfg.batch_size))

    runs = []
    for k in range(cfg.n_seeds):
        torch.manual_seed(cfg.seed + k)
        model = MNISTModel().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=cfg.fused_adam)

        res = fit_until_target(model, x_train, y_train, x_val, y_val, criterion, optimizer,
                               DEVICE, cfg.batch_size, cfg.target_acc, eval_every, cfg.epochs,
                               sync_loss=cfg.sync_loss)

        _, test_acc, t_inf = time_inference(model, x_test, y_test, DEVICE)
        res.update(test_acc=test_acc, t_inf=t_inf)
        runs.append(res)
        print(f"seed {k}: reached={res['reached']} | t_train={res['t_train']:.2f} s | "
              f"{res['steps']} steps ({res['epochs']:.2f} epochs) | "
              f"val acc={res['val_acc']:.4f} | test acc={test_acc:.4f} | inference={t_inf*1e3:.1f} ms")

    med = lambda key: statistics.median(r[key] for r in runs)
    t_train_med = med("t_train")
    std = statistics.stdev(r["t_train"] for r in runs) if len(runs) > 1 else 0.0

    print(f"\nMEDIAN over {len(runs)} seeds \n load {t_load:.2f} s \n "
          f"time to {cfg.target_acc} (val) {t_train_med:.2f} s (std {std:.2f}) \n "
          f"total {t_load + t_train_med:.2f} s")

    params = asdict(cfg)
    params.pop("experiment")
    save_results(
        experiment=cfg.experiment,
        params={"model": "cnn_course", "optimizer": "adam", "dtype": "fp32",
                **params, "eval_every": eval_every},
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
            "t_ms_per_step": statistics.median(r["t_train"] / r["steps"] * 1000 for r in runs),
            "t_inference_10k_ms": med("t_inf") * 1e3,
            "t_train_runs_s": [round(r["t_train"], 3) for r in runs],
            "test_acc_runs": [round(r["test_acc"], 4) for r in runs],
        },
    )

if __name__ == "__main__":
    run(parse_config())
