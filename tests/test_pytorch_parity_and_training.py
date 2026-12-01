"""PyTorch numerical parity tests and end-to-end CNN + MLP convergence tests."""

import ast
from pathlib import Path

import numpy as np
import torch
import torch.nn as tnn

from tensorlite import (
    Adam,
    BatchNorm2d,
    Conv2d,
    CrossEntropyLoss,
    DataLoader,
    Flatten,
    Linear,
    MaxPool2d,
    ReLU,
    Sequential,
    Tensor,
    TensorDataset,
    train_model,
)
from tensorlite.data import make_spirals, make_synthetic_digits


def test_core_package_has_zero_pytorch_or_tf_imports() -> None:
    core_dir = Path(__file__).resolve().parent.parent / "tensorlite"
    for py_file in core_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("torch", "tensorflow"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("torch", "tensorflow"))


def test_conv2d_batchnorm_linear_exact_parity_with_pytorch() -> None:
    rng = np.random.default_rng(123)
    x_np = rng.normal(0, 1, size=(4, 2, 6, 6))
    y_np = np.array([0, 1, 2, 1], dtype=np.int64)

    # TensorLite graph
    tl_conv = Conv2d(2, 3, kernel_size=3, stride=1, padding=1, seed=1)
    tl_bn = BatchNorm2d(3)
    tl_lin = Linear(3 * 6 * 6, 3, seed=2)

    # PyTorch graph with identical weights in float64
    pt_conv = tnn.Conv2d(2, 3, kernel_size=3, stride=1, padding=1, dtype=torch.float64)
    pt_bn = tnn.BatchNorm2d(3, dtype=torch.float64)
    pt_lin = tnn.Linear(3 * 6 * 6, 3, dtype=torch.float64)

    with torch.no_grad():
        pt_conv.weight.copy_(torch.tensor(tl_conv.weight.data))
        pt_conv.bias.copy_(torch.tensor(tl_conv.bias.data))
        pt_lin.weight.copy_(torch.tensor(tl_lin.weight.data))
        pt_lin.bias.copy_(torch.tensor(tl_lin.bias.data))

    # Forward + Backward
    tx = Tensor(x_np.copy(), requires_grad=True)
    tl_logits = tl_lin(tl_bn(tl_conv(tx)).relu().reshape(4, -1))
    tl_loss = CrossEntropyLoss()(tl_logits, y_np)
    tl_loss.backward()

    px = torch.tensor(x_np.copy(), dtype=torch.float64, requires_grad=True)
    pt_logits = pt_lin(torch.relu(pt_bn(pt_conv(px))).reshape(4, -1))
    pt_loss = tnn.CrossEntropyLoss()(pt_logits, torch.tensor(y_np))
    pt_loss.backward()

    assert np.allclose(tl_loss.data, pt_loss.item(), atol=1e-7)
    assert np.allclose(tx.grad, px.grad.numpy(), atol=1e-6)
    assert np.allclose(tl_conv.weight.grad, pt_conv.weight.grad.numpy(), atol=1e-6)
    assert np.allclose(tl_lin.weight.grad, pt_lin.weight.grad.numpy(), atol=1e-6)


def test_cnn_and_mlp_training_convergence() -> None:
    # 1. Spiral MLP convergence with Adam
    sx, sy = make_spirals(n_per_class=60, classes=3, seed=42)
    s_loader = DataLoader(TensorDataset(sx, sy), batch_size=30, shuffle=True, seed=42)
    mlp = Sequential(Linear(2, 32, seed=1), ReLU(), Linear(32, 32, seed=2), ReLU(), Linear(32, 3, seed=3))
    hist = train_model(mlp, Adam(mlp.parameters(), lr=0.03), CrossEntropyLoss(), s_loader, epochs=45)
    assert hist[-1]["accuracy"] >= 90.0

    # 2. CNN (Conv2d + BatchNorm2d + MaxPool2d + Linear) convergence on 8x8 synthetic digits
    dx, dy = make_synthetic_digits(n_samples=120, seed=42)
    d_loader = DataLoader(TensorDataset(dx, dy), batch_size=24, shuffle=True, seed=42)
    cnn = Sequential(
        Conv2d(1, 6, kernel_size=3, padding=1, seed=1),
        BatchNorm2d(6),
        ReLU(),
        MaxPool2d(2),
        Flatten(),
        Linear(6 * 4 * 4, 3, seed=2),
    )
    cnn_hist = train_model(cnn, Adam(cnn.parameters(), lr=0.02), CrossEntropyLoss(), d_loader, epochs=12)
    assert cnn_hist[-1]["accuracy"] >= 95.0
