import copy
import json
from pathlib import Path

import torch
from torch.ao.quantization import QConfigMapping, get_default_qconfig
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from src.baseline import CKPT, load_model
from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate, latency_ms, model_size_mb

OUT = Path("results") / "resnet50_int8.json"
CALIB_BATCHES = 32  # 32 batches x 32 images = 1 024 images for calibration


def quantize_int8(model, calib_loader, batches=CALIB_BATCHES):
    """Turn a fp32 model into an int8 CPU model (static quantization)."""
    model = copy.deepcopy(model).cpu().eval()  # never change the fp32 original
    mapping = QConfigMapping().set_global(get_default_qconfig("fbgemm"))

    images, _ = next(iter(calib_loader))  # one example batch: needed to trace
    prepared = prepare_fx(model, mapping, (images,))  # inserts the observers

    with torch.inference_mode():
        for i, (batch, _) in enumerate(calib_loader):
            prepared(batch)  # the observer records the activation ranges
            if i + 1 >= batches:
                break

    return convert_fx(prepared)  # observers -> int8 weights + scales


def main() -> None:
    torch.set_num_threads(8)  # a fixed number: latency stays comparable

    train_ds, _, test_ds, classes = build_splits(resolution=224)
    # Calibration on the train split. The augmentation is kept: it costs
    # nothing here and it shows the network a wide range of pixel values.
    calib_loader = make_loader(train_ds, batch_size=32, train=False, workers=4, device="cpu")
    test_loader = make_loader(test_ds, batch_size=64, train=False, workers=4, device="cpu")

    model, checkpoint = load_model(len(classes), CKPT, "cpu")
    print(f"checkpoint : epoch {checkpoint['epoch']} | val top1 {checkpoint['val_top1']:.2f}")

    fp32_cpu_ms = latency_ms(copy.deepcopy(model).cpu(), 224, "cpu")
    print(f"fp32 CPU latency: {fp32_cpu_ms:.2f} ms (for a fair comparison)", flush=True)

    model_int8 = quantize_int8(model, calib_loader)
    print("int8 model ready", flush=True)

    scores = evaluate(model_int8, test_loader, "cpu")
    row = {
        "model": "resnet50_int8",
        "top1": round(scores["top1"], 2),
        "top5": round(scores["top5"], 2),
        "params_m": round(count_params(model) / 1e6, 2),  # same network: 8-bit storage
        "size_mb": round(model_size_mb(model_int8), 2),
        "latency_ms": round(latency_ms(model_int8, 224, "cpu"), 2),
        "device": "cpu",
    }

    print("--- int8 (post-training quantization) ---")
    print(f"test top1 : {row['top1']:.2f}")
    print(f"test top5 : {row['top5']:.2f}")
    print(f"params    : {row['params_m']:.2f} M")
    print(f"size      : {row['size_mb']:.2f} MB")
    print(f"latency   : {row['latency_ms']:.2f} ms (cpu)")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(row, indent=2))
    print(f"saved -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
