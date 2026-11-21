import numpy as np
import torch

from src.config import DATA_DIR, VAL_SIZE

def load_data():
    x_train = np.load(DATA_DIR / "x_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    x_test = np.load(DATA_DIR / "x_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")

    x_train = x_train.reshape(x_train.shape[0], 1, 28, 28).astype("float32") / 255
    x_test = x_test.reshape(x_test.shape[0], 1, 28, 28).astype("float32") / 255

    x_train, y_train = torch.from_numpy(x_train), torch.from_numpy(y_train).long()
    x_test, y_test = torch.from_numpy(x_test), torch.from_numpy(y_test).long()

    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(x_train.shape[0], generator=g)
    val_idx, train_idx = perm[:VAL_SIZE], perm[VAL_SIZE:]

    return (
        x_train[train_idx], y_train[train_idx],
        x_train[val_idx], y_train[val_idx],
        x_test, y_test,
    )