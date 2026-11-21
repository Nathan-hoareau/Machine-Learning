import numpy as np
import torch

from src.config import DATA_DIR

def load_data():
    x_train = np.load(DATA_DIR / "x_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    x_test = np.load(DATA_DIR / "x_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    x_train = x_train.reshape(x_train.shape[0], 1, 28, 28).astype("float32") / 255
    x_test = x_test.reshape(x_test.shape[0], 1, 28, 28).astype("float32") / 255

    return (
        torch.from_numpy(x_train),
        torch.from_numpy(y_train).long(),
        torch.from_numpy(x_test),
        torch.from_numpy(y_test).long(),
    )
