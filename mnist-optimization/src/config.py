from pathlib import Path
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

BASELINE_PARAMS = {
    "model": "cnn_course",
    "optimizer": "adam",
    "lr": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "dtype": "fp32",
    "data_on_gpu": False,
    "target_acc": TARGET_ACC,
    "eval_every": EVAL_EVERY,
    "val_size": VAL_SIZE,
    "seed": RANDOM_SEED
}
