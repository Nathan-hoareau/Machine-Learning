import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet50

from src.baseline import CKPT, load_model
from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate, latency_ms, model_size_mb
from src.train import fit

KEEP = 0.5  # keep half of the inner channels
LAYERS = (3, 4)  # the two stages that hold most of the weights
EPOCHS = 4  # fine-tuning epochs after the cut
LR = 0.005
OUT_DIR = Path("checkpoints") / "pruned"
OUT = Path("results") / "resnet50_pruned.json"


def _keep_bn(bn, index):
    """New BatchNorm2d with only the channels listed in `index`."""
    new = nn.BatchNorm2d(len(index), eps=bn.eps, momentum=bn.momentum, affine=bn.affine)
    for name in ("weight", "bias", "running_mean", "running_var"):
        source = getattr(bn, name)
        if source is not None:
            getattr(new, name).data = source.data[index].clone()
    new.num_batches_tracked = bn.num_batches_tracked.clone()
    return new


def _keep_out(conv, index):
    """Same conv, but only the output channels listed in `index`."""
    new = nn.Conv2d(
        conv.in_channels, len(index), conv.kernel_size, conv.stride,
        conv.padding, conv.dilation, conv.groups, bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    new.weight.data = conv.weight.data[index].clone()
    if conv.bias is not None:
        new.bias.data = conv.bias.data[index].clone()
    return new


def _keep_in(conv, index):
    """Same conv, but only the input channels listed in `index`."""
    assert conv.groups == 1, "grouped convolution not supported"
    new = nn.Conv2d(
        len(index), conv.out_channels, conv.kernel_size, conv.stride,
        conv.padding, conv.dilation, bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    new.weight.data = conv.weight.data[:, index].clone()
    if conv.bias is not None:
        new.bias.data = conv.bias.data.clone()
    return new


def prune_bottleneck(block, keep):
    """Cut one Bottleneck block down to `keep` inner channels."""
    scores = block.conv2.weight.detach().abs().sum(dim=(1, 2, 3))  # per channel
    index = scores.argsort(descending=True)[:keep].sort().values  # keep the order

    block.conv1 = _keep_out(block.conv1, index)
    block.bn1 = _keep_bn(block.bn1, index)
    block.conv2 = _keep_in(_keep_out(block.conv2, index), index)
    block.bn2 = _keep_bn(block.bn2, index)
    block.conv3 = _keep_in(block.conv3, index)  # bn2 feeds conv3


def prune_model(model, keep_ratio=KEEP, layers=LAYERS):
    """Prune the inner width of every Bottleneck block of the given layers."""
    for number in layers:
        for block in getattr(model, f"layer{number}"):
            channels = max(1, round(block.conv1.out_channels * keep_ratio))
            prune_bottleneck(block, channels)
    return model


def build_pruned(num_classes, keep_ratio=KEEP, layers=LAYERS, path=OUT_DIR / "resnet50_best.pt", device="cuda"):
    """Rebuild the pruned architecture, then load its fine-tuned weights."""
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = prune_model(model, keep_ratio, layers)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_ds, val_ds, test_ds, classes = build_splits(resolution=224)
    train_loader = make_loader(train_ds, 32, train=True, workers=4, device=device)
    val_loader = make_loader(val_ds, 32, train=False, workers=4, device=device)

    model, checkpoint = load_model(len(classes), CKPT, device)
    print(f"checkpoint : epoch {checkpoint['epoch']} | val top1 {checkpoint['val_top1']:.2f}")

    before = count_params(model)
    model = prune_model(copy.deepcopy(model), KEEP, LAYERS)  # in place, on our copy
    print(f"params : {before / 1e6:.2f} M -> {count_params(model) / 1e6:.2f} M (keep {KEEP})", flush=True)

    cut = evaluate(model, val_loader, device)["top1"]  # val, never test
    print(f"val top1 right after the cut: {cut:.2f}", flush=True)

    best = fit(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR, out_dir=OUT_DIR)
    print(f"best val top1 after fine-tuning: {best:.2f}", flush=True)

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
