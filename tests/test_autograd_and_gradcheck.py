"""Finite-difference gradcheck, broadcasting unreduction, serialization, and API tests."""

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from tensorlite import (
    BatchNorm1d,
    BatchNorm2d,
    Conv2d,
    CrossEntropyLoss,
    Linear,
    Sequential,
    Tensor,
    gradcheck,
    load_model,
    save_model,
)
from tensorlite.server import create_app


def test_broadcasting_and_activations_gradcheck() -> None:
    a = Tensor([[1.2, -0.5, 0.8], [0.3, 1.4, -1.1]], requires_grad=True)
    b = Tensor([[0.4], [-0.9]], requires_grad=True)
    c = Tensor([0.2, -0.3, 0.5], requires_grad=True)

    res = gradcheck(lambda x, y, z: ((x + y) * z).gelu().sigmoid().tanh().sum(), (a, b, c))
    assert res["passed"] is True
    assert res["max_abs_error"] < 1e-6


def test_conv2d_batchnorm_and_crossentropy_gradcheck() -> None:
    rng = np.random.default_rng(7)
    x = Tensor(rng.normal(0.0, 1.0, size=(2, 2, 5, 5)), requires_grad=True)
    conv = Conv2d(2, 3, kernel_size=3, stride=1, padding=1, seed=7)
    bn = BatchNorm2d(3)
    targets = [0, 2]
    ce = CrossEntropyLoss()

    def forward_fn(inp: Tensor) -> Tensor:
        h = bn(conv(inp)).relu().mean(axis=(2, 3))
        return ce(h, targets)

    res = gradcheck(forward_fn, (x,))
    assert res["passed"] is True


def test_serialization_and_playground_api(tmp_path: Path) -> None:
    m1 = Sequential(Linear(4, 8, seed=10), BatchNorm1d(8), Linear(8, 3, seed=11))
    m1.eval()
    ckpt = tmp_path / "model.npz"
    save_model(m1, ckpt)

    m2 = Sequential(Linear(4, 8, seed=99), BatchNorm1d(8), Linear(8, 3, seed=99))
    load_model(m2, ckpt)
    m2.eval()

    x = Tensor(np.ones((2, 4)))
    assert np.allclose(m1(x).data, m2(x).data)

    with TestClient(create_app()) as client:
        assert client.get("/api/v1/health").status_code == 200
        tr = client.post("/api/v1/train", json={"optimizer": "adam", "activation": "tanh", "epochs": 25})
        assert tr.status_code == 200
        assert tr.json()["final_accuracy"] >= 70.0
        gc = client.get("/api/v1/gradcheck-demo")
        assert gc.status_code == 200
        assert gc.json()["gradcheck"]["passed"] is True
