import sys
import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, schedule

from src.config import BATCH_SIZE, DEVICE, LEARNING_RATE
from src.data_loader import load_data
from src.model import MNISTModel


def main() -> None:
    x_train, y_train, *_ = load_data()
    x_train, y_train = x_train.to(DEVICE), y_train.to(DEVICE)
    model = MNISTModel().to(DEVICE)
    fused = "--fused" in sys.argv
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=fused)
    model.train()

    sched = schedule(wait=5, warmup=5, active=20, repeat=1)  # 30 steps au total
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=sched, record_shapes=True) as prof:
        for _ in range(30):
            idx = torch.randint(0, x_train.shape[0], (BATCH_SIZE,), device=DEVICE)
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            prof.step()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
    prof.export_chrome_trace(f"results/trace_{"fused" if fused else "baseline"}.json")


if __name__ == "__main__":
    main()
