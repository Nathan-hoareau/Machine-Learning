from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_SEED = 42

BATCH_SIZE = 128
LEARNING_RATE = 0.001
MAX_EPOCHS = 20
TARGET_ACCURACY = 0.97

TRAIN_SIZE = 55000
VALIDATION_SIZE = 5000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)