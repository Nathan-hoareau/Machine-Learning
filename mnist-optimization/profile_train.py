import torch
import torch.nn as nn
from torch.profiler import ProfilerActivity, profile, schedule

from src.config import DEVICE, parse_config
from src.data_loader import load_data
from src.model import MNISTModel


def main() -> None:
    cfg = parse_config()

    x_train, y_train, *_ = load_data(cfg.val_size, as_uint8=cfg.uint8_load)
    x_train, y_train = x_train.to(DEVICE), y_train.to(DEVICE)
    if cfg.uint8_load:
        x_train = x_train.float().div_(255)

    model = MNISTModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, fused=cfg.fused_adam)
    model.train()

    sched = schedule(wait=5, warmup=5, active=20, repeat=1)  # 30 steps in total
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=sched, record_shapes=True) as prof:
        for _ in range(30):
            idx = torch.randint(0, x_train.shape[0], (cfg.batch_size,), device=DEVICE)
            xb, yb = x_train[idx], y_train[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            prof.step()

    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12))
    kind = "fused" if cfg.fused_adam else "adam"
    path = f"results/trace_bs{cfg.batch_size}_{kind}.json"
    prof.export_chrome_trace(path)
    print("trace saved to", path)


if __name__ == "__main__":
    main()