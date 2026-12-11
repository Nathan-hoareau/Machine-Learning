import json
from pathlib import Path

import torch

from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate, latency_ms, model_size_mb
from src.prune import KEEP, LAYERS, OUT_DIR as SHORT_DIR, build_pruned
from src.train import fit

EPOCHS = 8  # a second cosine cycle, shorter than the first one
LR = 0.004
OUT_DIR = Path("checkpoints") / "pruned_long"
OUT = Path("results") / "resnet50_pruned.json"


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device :", device, flush=True)

    train_ds, val_ds, test_ds, classes = build_splits(resolution=224)
    train_loader = make_loader(train_ds, 32, train=True, workers=4, device=device)
    val_loader = make_loader(val_ds, 32, train=False, workers=4, device=device)

    # Reload the architecture + the weights written by step 3.
    model, checkpoint = build_pruned(len(classes), KEEP, LAYERS, SHORT_DIR / "resnet50_best.pt", device)
    print(
        f"resume : epoch {checkpoint['epoch']} | val top1 {checkpoint['val_top1']:.2f} "
        f"| {count_params(model) / 1e6:.2f} M",
        flush=True,
    )

    best = fit(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR, out_dir=OUT_DIR)
    print(f"best val top1 after long fine-tuning: {best:.2f}", flush=True)

    # The best epoch is on disk: reload it, then use the test set once.
    model, _ = build_pruned(len(classes), KEEP, LAYERS, OUT_DIR / "resnet50_best.pt", device)
    test_loader = make_loader(test_ds, 64, train=False, workers=4, device=device)
    scores = evaluate(model, test_loader, device)

    row = {
        "model": "resnet50_pruned",
        "top1": round(scores["top1"], 2),
        "top5": round(scores["top5"], 2),
        "params_m": round(count_params(model) / 1e6, 2),
        "size_mb": round(model_size_mb(model), 2),
        "latency_ms": round(latency_ms(model, 224, device), 2),
        "device": device,
        "keep_ratio": KEEP,
        "layers": list(LAYERS),
        "finetune_epochs": 4 + EPOCHS,
    }

    print("--- pruned + fine-tuned ---")
    print(f"test top1 : {row['top1']:.2f}")
    print(f"test top5 : {row['top5']:.2f}")
    print(f"params    : {row['params_m']:.2f} M")
    print(f"size      : {row['size_mb']:.2f} MB")
    print(f"latency   : {row['latency_ms']:.2f} ms ({device})")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(row, indent=2))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
