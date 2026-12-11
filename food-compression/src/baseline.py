import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet50

from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate, latency_ms, model_size_mb

CKPT = Path("checkpoints/resnet50_best.pt")
OUT = Path("results") / "resnet50.json"


def load_model(num_classes: int, path=CKPT, device="cuda"):
    """Rebuild the architecture, then load our fine-tuned weights into it."""
    model = resnet50(weights=None)  # random ImageNet weights are useless here
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_ds, classes = build_splits(resolution=224)
    test_loader = make_loader(test_ds, batch_size=64, train=False, workers=4, device=device)

    model, checkpoint = load_model(len(classes), CKPT, device)
    print(f"checkpoint : epoch {checkpoint['epoch']} | val top1 {checkpoint['val_top1']:.2f}")
    print(f"test images: {len(test_ds)}", flush=True)

    scores = evaluate(model, test_loader, device)  # the one test evaluation
    row = {
        "model": "resnet50_fp32",
        "top1": round(scores["top1"], 2),
        "top5": round(scores["top5"], 2),
        "params_m": round(count_params(model) / 1e6, 2),
        "size_mb": round(model_size_mb(model), 2),
        "latency_ms": round(latency_ms(model, 224, device), 2),
        "device": device,
    }

    print("--- reference ---")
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
