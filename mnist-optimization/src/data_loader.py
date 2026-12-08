import numpy as np
import torch

from src.config import DATA_DIR

def load_data(val_size, as_uint8=False):
    x_train = np.load(DATA_DIR / "x_train.npy").reshape(-1, 1, 28, 28)
    y_train = np.load(DATA_DIR / "y_train.npy")
    x_test = np.load(DATA_DIR / "x_test.npy").reshape(-1, 1, 28, 28)
    y_test = np.load(DATA_DIR / "y_test.npy")

    if not as_uint8:
        x_train = x_train.astype("float32") / 255
        x_test = x_test.astype("float32") / 255

    x_train, y_train = torch.from_numpy(x_train), torch.from_numpy(y_train).long()
    x_test, y_test = torch.from_numpy(x_test), torch.from_numpy(y_test).long()

    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(x_train.shape[0], generator=g)
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    return (
        x_train[train_idx], y_train[train_idx],
        x_train[val_idx], y_train[val_idx],
        x_test, y_test,
    )