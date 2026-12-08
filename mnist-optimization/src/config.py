from dataclasses import dataclass, fields
from pathlib import Path
import argparse
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 42

BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3
TARGET_ACC = 0.97
EVAL_EVERY = 100
VAL_SIZE = 5000
N_SEEDS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class Config:
    experiment: str = "run"
    n_seeds: int = 5
    seed: int = 42
    batch_size: int = 512
    lr: float = 8e-3
    epochs: int = 10
    target_acc: float = 0.97
    val_size: int = 5000
    eval_every_samples: int = 3200
    data_on_gpu: bool = True
    sync_loss: bool = False
    fused_adam: bool = True
    uint8_load: bool = True

PRESETS = {
    "baseline": dict(data_on_gpu=False, sync_loss=True, fused_adam=False, uint8_load=False),
}

def parse_config() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default=None)
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            p.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            p.add_argument(flag, type=f.type, default=None)
    args = vars(p.parse_args())
    preset = PRESETS.get(args.pop("preset"), {})
    cli = {k: v for k, v in args.items() if v is not None}
    return Config(**{**preset, **cli})