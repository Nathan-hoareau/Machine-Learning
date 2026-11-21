import time
import torch

from src.utils import sync


def train_one_epoch(model, x, y, criterion, optimizer, device, batch_size):
    model.train()
    n = x.shape[0]
    perm = torch.randperm(n)
    epoch_loss, epoch_correct = 0.0, 0
    for i in range(0, n, batch_size):
        idx = perm[i : i + batch_size]
        xb = x[idx].to(device)
        yb = y[idx].to(device)

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * yb.size(0)
        epoch_correct += (out.argmax(1) == yb).sum().item()
    return epoch_loss / n, epoch_correct / n


def fit(model, x, y, criterion, optimizer, device, batch_size, epochs):
    sync(device)
    t0 = time.perf_counter()
    for epoch in range(epochs):
        loss, acc = train_one_epoch(model, x, y, criterion, optimizer, device, batch_size)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {loss:.4f} - accuracy: {acc:.4f}")
    sync(device)
    return time.perf_counter() - t0
