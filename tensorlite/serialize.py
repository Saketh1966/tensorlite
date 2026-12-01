"""Safe .npz model serialization and reusable training loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tensorlite.data import DataLoader
from tensorlite.nn import Module
from tensorlite.optim import Optimizer
from tensorlite.tensor import Tensor


def save_model(model: Module, path: str | Path) -> Path:
    """Save model state_dict securely to .npz without pickle."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **model.state_dict())
    return p


def load_model(model: Module, path: str | Path) -> Module:
    """Load model state_dict from .npz with allow_pickle=False."""
    with np.load(path, allow_pickle=False) as data:
        state = {k: data[k] for k in data.files}
    model.load_state_dict(state)
    return model


def train_model(
    model: Module,
    optimizer: Optimizer,
    loss_fn: Module,
    loader: DataLoader,
    epochs: int = 30,
) -> list[dict[str, Any]]:
    """Standard training loop returning per-epoch loss and accuracy history."""
    history: list[dict[str, Any]] = []
    model.train(True)

    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        correct = 0
        total = 0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(Tensor(bx, requires_grad=False))
            loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.data) * len(by)
            preds = np.argmax(logits.data, axis=-1)
            correct += int(np.sum(preds == by))
            total += len(by)

        history.append(
            {
                "epoch": epoch,
                "loss": round(loss_sum / max(1, total), 5),
                "accuracy": round(correct / max(1, total) * 100.0, 2),
            }
        )
    return history
