import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.baseline import CKPT, load_model
from src.data import build_splits, make_loader
from src.metrics import count_params, evaluate, latency_ms, model_size_mb

EPOCHS = 12
BATCH_SIZE = 32
LR = 0.005
WEIGHT_DECAY = 5e-4
ALPHA = 0.3  # weight of the hard-label loss; the rest goes to the teacher
TEMPERATURE = 4.0
PATIENCE = 3
LOG_EVERY = 200
OUT_DIR = Path("checkpoints") / "distill"
OUT = Path("results") / "resnet18_distill.json"


def build_student(num_classes: int) -> nn.Module:
    """ResNet-18 pre-trained on ImageNet, with a new 101-class head."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def distill_one_epoch(student, teacher, loader, optimizer, device) -> float:
    """One pass over the training set. Returns the mean loss over images."""
    student.train()
    teacher.eval()  # frozen teacher: no gradient, no BatchNorm update
    total_loss = 0.0
    seen = 0
    start = time.perf_counter()

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad():
            teacher_logits = teacher(images)  # the same augmented images
        logits = student(images)

        soft = F.kl_div(
            F.log_softmax(logits / TEMPERATURE, dim=1),
            F.softmax(teacher_logits / TEMPERATURE, dim=1),
            reduction="batchmean",
        ) * TEMPERATURE**2
        hard = F.cross_entropy(logits, targets, label_smoothing=0.1)
        loss = (1 - ALPHA) * soft + ALPHA * hard

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * targets.numel()
        seen += targets.numel()

        if step % LOG_EVERY == 0:
            rate = seen / (time.perf_counter() - start)
            print(f"  step {step}/{len(loader)} | loss {loss.item():.3f} | {rate:.0f} img/s", flush=True)

    return total_loss / seen


def fit_distill(student, teacher, train_loader, val_loader, device) -> float:
    """Train the student, evaluate on val after each epoch, keep the best."""
    student = student.to(device)
    teacher = teacher.to(device)
    optimizer = torch.optim.SGD(
        student.parameters(), lr=LR, momentum=0.9, nesterov=True, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUT_DIR / "resnet18_best.pt"
    history = []
    best_top1 = 0.0
    bad_epochs = 0

    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train_loss = distill_one_epoch(student, teacher, train_loader, optimizer, device)
        scores = evaluate(student, val_loader, device)  # sets student.eval() itself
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
            f"epoch {epoch:2d}/{EPOCHS} | loss {train_loss:.3f} "
            f"| val top1 {scores['top1']:.2f} | val top5 {scores['top5']:.2f} "
            f"| {elapsed / 60:.1f} min",
            flush=True,
        )

        if train_loss != train_loss:  # NaN check
            raise RuntimeError("train loss is NaN: lower LR or check the data")

        if scores["top1"] > best_top1:
            best_top1 = scores["top1"]
            bad_epochs = 0
            torch.save(
                {"model": student.state_dict(), "epoch": epoch, "val_top1": best_top1},
                best_path,
            )
            print(f"  saved -> {best_path} (val top1 {best_top1:.2f})", flush=True)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"early stop: no gain for {PATIENCE} epochs", flush=True)
                break

    (OUT_DIR / "resnet18_history.json").write_text(json.dumps(history, indent=2))
    return best_top1


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device :", device, flush=True)

    train_ds, val_ds, test_ds, classes = build_splits(resolution=224)
    train_loader = make_loader(train_ds, BATCH_SIZE, train=True, workers=4, device=device)
    val_loader = make_loader(val_ds, 32, train=False, workers=4, device=device)

    teacher, checkpoint = load_model(len(classes), CKPT, device)
    teacher.eval()
    print(f"teacher : epoch {checkpoint['epoch']} | val top1 {checkpoint['val_top1']:.2f}", flush=True)

    student = build_student(len(classes))
    print(f"student : {count_params(student) / 1e6:.2f} M (ResNet-18)", flush=True)

    best = fit_distill(student, teacher, train_loader, val_loader, device)
    print(f"best val top1 after distillation: {best:.2f}", flush=True)

    # Reload the best epoch from disk, then use the test set once.
    student = build_student(len(classes))
    student.load_state_dict(torch.load(OUT_DIR / "resnet18_best.pt", map_location=device)["model"])
    student = student.to(device)

    test_loader = make_loader(test_ds, 64, train=False, workers=4, device=device)
    scores = evaluate(student, test_loader, device)

    row = {
        "model": "resnet18_distill",
        "top1": round(scores["top1"], 2),
        "top5": round(scores["top5"], 2),
        "params_m": round(count_params(student) / 1e6, 2),
        "size_mb": round(model_size_mb(student), 2),
        "latency_ms": round(latency_ms(student, 224, device), 2),
        "device": device,
        "teacher": "resnet50",
        "alpha": ALPHA,
        "temperature": TEMPERATURE,
        "epochs": EPOCHS,
    }

    print("--- distilled ResNet-18 ---")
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
