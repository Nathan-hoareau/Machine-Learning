from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2 as T

MEAN = (0.485, 0.456, 0.406)  # ImageNet statistics
STD = (0.229, 0.224, 0.225)


def train_transform(resolution: int):
    """Augmented transform used to train a model."""
    return T.Compose(
        [
            T.ToImage(),  # JPEG file -> PIL image with 3 channels
            T.RandomResizedCrop(resolution, scale=(0.35, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.TrivialAugmentWide(),  # strong but cheap augmentation
            T.ToDtype(torch.float32, scale=True),  # uint8 [0,255] -> float [0,1]
            T.Normalize(MEAN, STD),
        ]
    )


def eval_transform(resolution: int):
    """Deterministic transform used for val and test."""
    return T.Compose(
        [
            T.ToImage(),
            T.Resize(resolution, antialias=True),
            T.CenterCrop(resolution),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(MEAN, STD),
        ]
    )


def build_splits(data_root="data", resolution=224, val_size=5000, seed=0):
    """Build the three splits and return them with the class names."""
    root = str(Path(data_root))

    # Same files, two different transforms: one for train, one for val.
    train_pool = datasets.Food101(
        root, split="train", transform=train_transform(resolution), download=True
    )
    val_pool = datasets.Food101(
        root, split="train", transform=eval_transform(resolution), download=False
    )
    test_set = datasets.Food101(
        root, split="test", transform=eval_transform(resolution), download=False
    )

    # Fixed permutation: the same images go to val at every run.
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(train_pool), generator=generator).tolist()
    val_idx = order[:val_size]
    train_idx = order[val_size:]

    return (
        Subset(train_pool, train_idx),
        Subset(val_pool, val_idx),
        test_set,
        train_pool.classes,
    )


def make_loader(dataset, batch_size=32, train=False, workers=4, device="cuda"):
    """Wrap a dataset into a DataLoader with sensible defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=(device == "cuda"),
        drop_last=train,  # keeps every batch the same size
        persistent_workers=(workers > 0),
    )


if __name__ == "__main__":
    train_ds, val_ds, test_ds, classes = build_splits(resolution=224)
    print("classes:", len(classes), classes[:3])
    print("sizes :", len(train_ds), len(val_ds), len(test_ds))

    x, y = next(iter(make_loader(train_ds, batch_size=8, train=True, workers=0, device="cpu")))
    print("batch :", tuple(x.shape), x.dtype, float(x.min()), float(x.max()))
    print("labels:", y.tolist())
