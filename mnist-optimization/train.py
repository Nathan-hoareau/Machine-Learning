import time
import json
import csv
import torch
import torch.nn as nn
import torch.optim as optim

from src.config import (
    DEVICE,
    LEARNING_RATE,
    MAX_EPOCHS,
    TARGET_ACCURACY,
    MODEL_DIR,
    RESULTS_DIR,
    RANDOM_SEED
)

from src.data_loader import load_data
from src.model import MNISTModel
from src.engine import train_model
from src.evaluation import evaluate_model, measure_inference

def main():
    torch.manual_seed(RANDOM_SEED)

    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(RANDOM_SEED)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    start_total = time.perf_counter()

    train_loader, validation_loader, test_loader = load_data()

    data_loading_time = time.perf_counter() - start_total

    print(f"Data loading time: {data_loading_time:.2f}s")

    model = MNISTModel().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history, training_time = train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=DEVICE,
        max_epochs=MAX_EPOCHS,
        target_accuracy=TARGET_ACCURACY
    )

    test_accuracy, test_loss = evaluate_model(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    batch_latency, image_latency = measure_inference(
        model,
        test_loader,
        DEVICE
    )

    total_time = data_loading_time + training_time

    torch.save(
        model.state_dict(),
        MODEL_DIR / "mnist_baseline.pth"
    )
    print("Model saved successfully.")

    with open(
        RESULTS_DIR / "baseline_history.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)
    print("Training history saved successfully.")

    print("\n========== BASELINE RESULTS ==========")
    print(f"Epochs: {len(history)}")
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Data loading time: {data_loading_time:.2f}s")
    print(f"Training time: {training_time:.2f}s")
    print(f"Total time: {total_time:.2f}s")
    print(f"Batch inference latency: {batch_latency:.4f}ms")
    print(f"Per-image inference latency: {image_latency:.4f}ms")

    baseline_results = {
        "model": "Fully Connected Neural Network",
        "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU",
        "epochs": len(history),
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "data_loading_time_seconds": data_loading_time,
        "training_time_seconds": training_time,
        "total_time_seconds": total_time,
        "batch_inference_latency_ms": batch_latency,
        "image_inference_latency_ms": image_latency,
        "batch_size": 128,
        "learning_rate": LEARNING_RATE
    }

    with open(RESULTS_DIR / "baseline_results.json", "w") as file:
        json.dump(baseline_results, file, indent=4)

if __name__ == "__main__":
    main()