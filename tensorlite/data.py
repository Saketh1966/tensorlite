"""Dataset, DataLoader, and synthetic classification/vision benchmark datasets."""

from __future__ import annotations

from typing import Iterator

import numpy as np


class Dataset:
    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        assert len(x) == len(y)
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        return self.x[idx], self.y[idx]


class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int = 32, shuffle: bool = True, seed: int = 42) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(self.dataset)
        indices = np.arange(n)
        if self.shuffle:
            self.rng.shuffle(indices)
        for start in range(0, n, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            xs, ys = zip(*(self.dataset[int(i)] for i in batch_idx), strict=True)
            yield np.stack(xs, axis=0), np.asarray(ys)


def make_spirals(n_per_class: int = 100, classes: int = 3, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.zeros((n_per_class * classes, 2), dtype=np.float64)
    y = np.zeros(n_per_class * classes, dtype=np.int64)
    for c in range(classes):
        ix = range(n_per_class * c, n_per_class * (c + 1))
        r = np.linspace(0.05, 1.0, n_per_class)
        t = np.linspace(c * 4.0, (c + 1) * 4.0, n_per_class) + rng.normal(0.0, 0.22, n_per_class)
        x[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    return x, y


def make_synthetic_digits(n_samples: int = 180, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean 8x8 1-channel synthetic pattern images (0=horizontal, 1=vertical, 2=diagonal)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.15, size=(n_samples, 1, 8, 8))
    y = np.arange(n_samples) % 3
    for i, label in enumerate(y):
        if label == 0:
            x[i, 0, 3:5, 1:7] += 1.5
        elif label == 1:
            x[i, 0, 1:7, 3:5] += 1.5
        else:
            for k in range(1, 7):
                x[i, 0, k, k] += 1.5
    return x, y
