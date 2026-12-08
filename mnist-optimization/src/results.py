import json
import platform
import pandas as pd
import torch

from datetime import datetime
from src.config import RESULTS_DIR

def hardware_info() -> dict:
    info = {
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    return info

def next_run_name(experiment: str) -> str:
    n = 1
    while (RESULTS_DIR / f"{experiment}_run{n}.json").exists():
        n += 1
    return f"{experiment}_run{n}"

def save_results(experiment: str, params: dict, metrics: dict) -> None:
    metrics = {k: round(v, 4) if isinstance(v, float) else v for k, v, in metrics.items()}
    name = next_run_name(experiment)
    date = datetime.now().isoformat(timespec="seconds")

    record = {"name": name, "date": date, "hardware": hardware_info(),
              "params": params, "metrics": metrics}
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(record, f, indent=4)

    row = pd.DataFrame([{"name": name, "date": date, **params, **metrics}])
    summary = RESULTS_DIR / "summary.csv"
    if summary.exists():
        row = pd.concat([pd.read_csv(summary), row], ignore_index=True)
    row.to_csv(summary, index=False)
