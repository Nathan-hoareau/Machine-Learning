import os

import numpy as np
from torchvision import datasets

DATA_DIR = "data"

def main() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    train = datasets.MNIST(root=DATA_DIR, train=True, download=True)
    test = datasets.MNIST(root=DATA_DIR, train=False, download=True)

    np.save(os.path.join(DATA_DIR, "x_train"), train.data.numpy())
    np.save(os.path.join(DATA_DIR, "y_train"), train.targets.numpy().astype(np.uint8))
    np.save(os.path.join(DATA_DIR, "x_test"), test.data.numpy())
    np.save(os.path.join(DATA_DIR, "y_test"), test.targets.numpy().astype(np.uint8))
    print("saved data/x_train.npy, y_train.npy, x_test.npy, y_test.npy")


if __name__ == "__main__":
    main()
