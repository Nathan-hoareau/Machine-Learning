import time
import torch

from src.utils import sync
from src.evaluation import evaluate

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

def fit_until_target(model, x, y, x_val, y_val, criterion, optimizer, device,
                     batch_size, target_acc, eval_every, max_epochs, sync_loss=True):
    n = x.shape[0]
    step, t_eval, running_loss, val_acc = 0, 0.0, 0.0, 0.0
    sync(device)
    t_start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n, device=x.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = x[idx].to(device)
            yb = y[idx].to(device)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            if sync_loss:
                running_loss += loss.item()
            step += 1

            if step % eval_every == 0:
                sync(device)
                t0 = time.perf_counter()
                _, val_acc = evaluate(model, x_val, y_val, device)
                model.train()
                sync(device)
                t_eval += time.perf_counter() - t0

                if val_acc >= target_acc:
                    t_train = time.perf_counter() - t_start - t_eval
                    return {"reached": True, "t_train": t_train, "steps": step,
                            "epochs": step / (n / batch_size), "val_acc": val_acc}

    sync(device)
    t_train = time.perf_counter() - t_start - t_eval
    return {"reached": False, "t_train": t_train, "steps": step,
            "epochs": max_epochs, "val_acc": val_acc}
