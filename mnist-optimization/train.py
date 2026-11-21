import time
import torch
import torch.nn as nn
import argparse

from src.config import (
    BATCH_SIZE,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    MODEL_DIR,
    RANDOM_SEED,
    BASELINE_PARAMS
)
from src.data_loader import load_data
from src.engine import fit
from src.evaluation import time_inference
from src.model import MNISTModel
from src.results import save_results

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="baseline")
    args = parser.parse_args()

    print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
    torch.manual_seed(RANDOM_SEED)

    t0 = time.perf_counter()
    x_train, y_train, x_test, y_test = load_data()
    t_load = time.perf_counter() - t0

    model = MNISTModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    t_train = fit(model, x_train, y_train, criterion, optimizer, DEVICE, BATCH_SIZE, EPOCHS)

    test_loss, test_acc, t_inference = time_inference(model, x_test, y_test, DEVICE)

    print("\nevaluate the model")
    print(f"test loss: {test_loss:.4f} - test accuracy: {test_acc:.4f}")
    print(f"data loading : {t_load:.2f} s")
    print(f"training     : {t_train:.2f} s")
    print(f"total        : {t_load + t_train:.2f} s")
    print(f"inference on the 10000 test images : {t_inference * 1e3:.1f} ms")

    torch.save(model.state_dict(), MODEL_DIR / "mnist_course_baseline.pth")
    save_results(
        experiment=args.experiment,
        params=BASELINE_PARAMS,
        metrics={
            "test_accuracy": test_acc,
            "test_loss": test_loss,
            "t_load_s": t_load,
            "t_train_s": t_train,
            "t_total_s": t_load + t_train,
            "t_inference_10k_ms": t_inference * 1e3,
        },
    )

if __name__ == "__main__":
    main()
