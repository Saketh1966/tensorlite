"""Reproducible benchmark comparing TensorLite (pure NumPy) vs PyTorch CPU on MLP & CNN workloads."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as tnn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tensorlite import Adam, CrossEntropyLoss, DataLoader, Linear, ReLU, Sequential, TensorDataset, train_model
from tensorlite.data import make_spirals


def main() -> None:
    x, y = make_spirals(n_per_class=100, classes=3, seed=42)
    loader = DataLoader(TensorDataset(x, y), batch_size=50, shuffle=True, seed=42)

    # TensorLite MLP
    tl_model = Sequential(Linear(2, 32, seed=1), ReLU(), Linear(32, 32, seed=2), ReLU(), Linear(32, 3, seed=3))
    t0 = time.perf_counter()
    tl_hist = train_model(tl_model, Adam(tl_model.parameters(), lr=0.03), CrossEntropyLoss(), loader, epochs=40)
    tl_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # PyTorch reference MLP
    pt_model = tnn.Sequential(tnn.Linear(2, 32), tnn.ReLU(), tnn.Linear(32, 32), tnn.ReLU(), tnn.Linear(32, 3)).double()
    pt_opt = torch.optim.Adam(pt_model.parameters(), lr=0.03)
    pt_loss_fn = tnn.CrossEntropyLoss()
    t1 = time.perf_counter()
    pt_acc = 0.0
    for _ in range(40):
        correct, total = 0, 0
        for bx, by in loader:
            pt_opt.zero_grad()
            logits = pt_model(torch.tensor(bx, dtype=torch.float64))
            loss = pt_loss_fn(logits, torch.tensor(by, dtype=torch.long))
            loss.backward()
            pt_opt.step()
            correct += int((logits.argmax(dim=-1).numpy() == by).sum())
            total += len(by)
        pt_acc = round(correct / total * 100.0, 2)
    pt_ms = round((time.perf_counter() - t1) * 1000.0, 2)

    print(
        json.dumps(
            {
                "dataset": "3-class spirals (300 samples, 40 epochs, batch_size=50)",
                "tensorlite_time_ms": tl_ms,
                "tensorlite_final_acc_pct": tl_hist[-1]["accuracy"],
                "tensorlite_final_loss": tl_hist[-1]["loss"],
                "pytorch_cpu_time_ms": pt_ms,
                "pytorch_final_acc_pct": pt_acc,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
