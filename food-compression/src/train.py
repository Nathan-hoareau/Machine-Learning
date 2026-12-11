import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate

EPOCHS = 12
BATCH_SIZE = 32
LR = 0.01
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
PATIENCE = 3  # stop if val top-1 does not improve for 3 epochs
LOG_EVERY = 200  # one line of progress every 200 batches
OUT_DIR = Path("checkpoints")


def build_model(num_classes: int) -> nn.Module:
    """ResNet-50 pre-trained on ImageNet, with a new 101-class head."""
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    """One pass over the training set. Returns the mean loss over images."""
    model.train()
    total_loss = 0.0
    seen = 0
    start = time.perf_counter()

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        loss = criterion(model(images), targets)

        optimizer.zero_grad(set_to_none=True)  # frees the old gradients
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * targets.numel()
        seen += targets.numel()

        if step % LOG_EVERY == 0:
            rate = seen / (time.perf_counter() - start)
            print(f"  step {step}/{len(loader)} | loss {loss.item():.3f} | {rate:.0f} img/s", flush=True)

    return total_loss / seen


def fit(
    model,
    train_loader,
    val_loader,
    device,
    epochs=EPOCHS,
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    patience=PATIENCE,
    out_dir=OUT_DIR,
) -> float:
    """Train, evaluate on val after each epoch, keep the best model."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay
    )
    # Cosine decay: the step gets smaller and smaller, down to almost zero.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "resnet50_best.pt"
    history = []
    best_top1 = 0.0
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scores = evaluate(model, val_loader, device)  # sets model.eval() itself
        scheduler.step()
        elapsed = time.perf_counter() - start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_top1": scores["top1"],
                "val_top5": scores["top5"],
                "seconds": elapsed,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch {epoch:2d}/{epochs} | loss {train_loss:.3f} "
            f"| val top1 {scores['top1']:.2f} | val top5 {scores['top5']:.2f} "
            f"| {elapsed / 60:.1f} min",
            flush=True,
        )

        if train_loss != train_loss:  # NaN check: stop before the weights are lost
            raise RuntimeError("train loss is NaN: lower LR or check the data")

        if scores["top1"] > best_top1:
            best_top1 = scores["top1"]
            bad_epochs = 0
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "val_top1": best_top1},
                best_path,
            )
            print(f"  saved -> {best_path} (val top1 {best_top1:.2f})", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stop: no gain for {patience} epochs", flush=True)
                break

    (out_dir / "resnet50_history.json").write_text(json.dumps(history, indent=2))
    return best_top1


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True  # faster: same image size at every step
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device :", device, flush=True)

    train_ds, val_ds, _, classes = build_splits(resolution=224)
    train_loader = make_loader(train_ds, BATCH_SIZE, train=True, workers=4, device=device)
    val_loader = make_loader(val_ds, 32, train=False, workers=4, device=device)

    model = build_model(len(classes))
    print("params :", round(count_params(model) / 1e6, 2), "M", flush=True)

    best_top1 = fit(model, train_loader, val_loader, device)
    print(f"best val top1: {best_top1:.2f}", flush=True)


if __name__ == "__main__":
    main()
