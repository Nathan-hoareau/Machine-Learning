"""Load the Fashion-MNIST dataset (Zalando Research).

70,000 grayscale images of 28 x 28 pixels (60,000 "train" + 10,000 "test" in the
original release), 10 balanced classes of clothes. For clustering, the labels are
never used to fit the models: they are only used afterwards to score the clusters,
so the two original parts are merged into one set of 70,000 samples.

Each image is flattened into a vector of 784 features (pixel intensities),
rescaled from [0, 255] to [0, 1].
"""

import gzip
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
SEED = 0

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _read(name: str, offset: int) -> np.ndarray:
    path = DATA_DIR / FILES[name]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + FILES[name], path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load() -> tuple[np.ndarray, np.ndarray]:
    """Return X of shape (70000, 784) in [0, 1] (float32) and y of shape (70000,)."""
    X = np.concatenate([_read("train_images", 16), _read("test_images", 16)])
    y = np.concatenate([_read("train_labels", 8), _read("test_labels", 8)])
    return X.reshape(-1, 784).astype(np.float32) / 255.0, y.astype(np.int64)
