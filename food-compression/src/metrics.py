import io
import statistics
import time

import torch

from torchvision.models import resnet50
from src.data import build_splits, make_loader

def count_params(model) -> int:
    """Number of trainable and frozen parameters."""
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model) -> float:
    """Real size of the saved weights, in MB (1 MB = 1 000 000 bytes).

    Measured by serialization, not with params x 4 bytes: a quantized
    model stores int8 tensors, and the two numbers then disagree.
    """
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1e6


@torch.inference_mode()
def evaluate(model, loader, device="cuda") -> dict:
    """Top-1 and top-5 accuracy on a whole loader, in percent."""
    model.eval()
    top1 = top5 = total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        k = min(5, logits.shape[1])  # a 3-class model has no top-5
        best = logits.topk(k, dim=1).indices
        top1 += (best[:, 0] == targets).sum().item()
        top5 += (best == targets[:, None]).any(dim=1).sum().item()
        total += targets.numel()
    return {"top1": 100.0 * top1 / total, "top5": 100.0 * top5 / total, "n": total}


@torch.inference_mode()
def latency_ms(model, resolution=224, device="cuda", threads=8, warmup=10, runs=30) -> float:
    """Median time to classify one image, in milliseconds (batch of 1)."""
    model.eval().to(device)
    if device == "cpu":
        torch.set_num_threads(threads)  # otherwise the number changes every run

    image = torch.randn(1, 3, resolution, resolution, device=device)
    for _ in range(warmup):  # first calls are slow
        model(image)

    times = []
    for _ in range(runs):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(image)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(1000.0 * (time.perf_counter() - start))
    return statistics.median(times)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_ds, classes = build_splits(resolution=224)
    test_loader = make_loader(test_ds, batch_size=64, workers=4, device=device)

    model = resnet50(weights=None)  # random init: the score must be chance
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model = model.to(device)

    print("scores :", evaluate(model, test_loader, device))
    print("params :", round(count_params(model) / 1e6, 2), "M")
    print("size   :", round(model_size_mb(model), 2), "MB")
    print("latency:", round(latency_ms(model, 224, device), 2), "ms")
