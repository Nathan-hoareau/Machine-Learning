import time
import torch
import torch.nn as nn

from src.utils import sync

@torch.no_grad()
def evaluate(model, x, y, device, batch_size: int = 1000):
    """Returns (loss, accuracy) of `model` on (x, y)."""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    correct, total_loss = 0, 0.0
    for i in range(0, x.shape[0], batch_size):
        xb = x[i : i + batch_size].to(device)
        yb = y[i : i + batch_size].to(device)
        out = model(xb)
        total_loss += criterion(out, yb).item()
        correct += (out.argmax(1) == yb).sum().item()
    return total_loss / x.shape[0], correct / x.shape[0]


@torch.no_grad()
def time_inference(model, x, y, device):
    sync(device)
    t0 = time.perf_counter()
    loss, acc = evaluate(model, x, y, device)
    sync(device)
    return loss, acc, time.perf_counter() - t0
