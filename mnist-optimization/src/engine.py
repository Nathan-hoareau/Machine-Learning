import time
import torch

from src.evaluation import evaluate_model

def train_model(
    model,
    train_loader,
    validation_loader,
    criterion,
    optimizer,
    device,
    max_epochs,
    target_accuracy    
):
    history = []

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
        train_loss = total_loss / total_samples

        validation_accuracy, validation_loss = evaluate_model(
            model,
            validation_loader,
            criterion,
            device
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed_time = time.perf_counter() - start_time

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
            "elapsed_seconds": elapsed_time
        })

        print(
            f"Epoch {epoch + 1}/{max_epochs} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {validation_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy * 100:.2f}% | "
            f"Elapsed: {elapsed_time:.2f}s"
        )

        if validation_accuracy >= target_accuracy:
            print("Validation target reached!")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()

    return history, (time.perf_counter() - start_time)
