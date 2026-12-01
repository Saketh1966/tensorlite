<p align="center">
  <img src="assets/banner.svg" alt="TensorLite Banner" width="100%" />
</p>

<h1 align="center">TensorLite</h1>

<p align="center">
  <strong>Lightweight Deep Learning Framework Built from Scratch in Pure NumPy — Dynamic Autograd, Broadcasting, im2col Conv2d, BatchNorm, Optimizers, Gradient Checking, PyTorch Parity Tests, and Interactive Playground.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Core-Pure%20NumPy%20(Zero%20Torch%2FTF)-ec4899" alt="Pure NumPy" />
  <img src="https://img.shields.io/badge/PyTorch%20Parity-Verified%20(1e--6)-22c55e" alt="PyTorch Parity" />
  <img src="https://img.shields.io/badge/License-MIT-22c55e" alt="MIT License" />
</p>

---

## Playground Preview

<p align="center">
  <img src="assets/playground_overview.png" alt="TensorLite Interactive Playground" width="100%" />
</p>

*Interactive pure-NumPy playground training a 3-layer MLP on 3-class spirals with live 24x24 decision boundary, loss curve, finite-difference gradcheck, and computational DAG inspection.*

---

## Implemented Core (Zero PyTorch / TensorFlow in `tensorlite/`)

- **Autograd Engine (`tensorlite/tensor.py`)**: Dynamic computational DAG, topological sort `backward()`, exact broadcasting un-reduction (`unbroadcast()`), `matmul`, `reshape`, `transpose`, `sum`, `mean`, and `export_graph()`.
- **Layers & Losses (`tensorlite/nn.py`)**: `Module`, `Sequential`, `Linear`, `Conv2d` (`im2col`/`col2im`), `MaxPool2d`, `Flatten`, `BatchNorm1d`, `BatchNorm2d` (with `train()`/`eval()` running stats & analytical backward pass), `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `GELU`, `Softmax`, `MSELoss`, `CrossEntropyLoss`, `BCEWithLogitsLoss`.
- **Optimizers & Data (`tensorlite/optim.py`, `data.py`, `serialize.py`)**: `SGD`, `Momentum`, `Adam` (bias-corrected moments), `TensorDataset`, `DataLoader`, `train_model`, and safe `.npz` (`allow_pickle=False`) checkpointing.
- **Verification (`tensorlite/gradcheck.py`)**: Central finite-difference Jacobian checker plus automated PyTorch parity suite (`tests/test_pytorch_parity_and_training.py`).

---

## Architecture

```mermaid
flowchart LR
    Data["TensorDataset & DataLoader"] --> Layers["Layers (Linear, im2col Conv2d, BatchNorm2d)"]
    Layers --> Tensor["Tensor Autograd DAG + unbroadcast()"]
    Tensor --> Loss["Stable CrossEntropy / MSE / BCE"]
    Loss --> Back["Topological backward()"]
    Back --> Optim["SGD / Momentum / Adam"]
    Tensor --> Gradcheck["Finite-Difference Gradcheck"]
    Layers --> UI["FastAPI + React Interactive Playground"]
```

---

## Quick Start

```bash
git clone https://github.com/Saketh1966/tensorlite.git
cd tensorlite

python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -e ".[dev]"

cd frontend
npm install
npm run build
cd ..

uvicorn tensorlite.server:app --host 127.0.0.1 --port 8004
```

Open `http://127.0.0.1:8004` for the interactive playground.

---

## Measured Benchmark & Parity Results

Executed via `python benchmarks/run_benchmarks.py` (3-class spirals, 300 samples, 40 epochs, batch size 50, `float64`):

| Framework | Time (40 Epochs) | Final Accuracy | Final Loss |
|---|---|---|---|
| **TensorLite (Pure NumPy)** | **241.96 ms** | **100.0%** | **0.00105** |
| PyTorch CPU Reference | 247.21 ms | 100.0% | - |

`tests/test_pytorch_parity_and_training.py` verifies forward loss (`atol=1e-7`) and input/weight gradients (`atol=1e-6`) for `Conv2d -> BatchNorm2d -> ReLU -> Linear -> CrossEntropyLoss` against PyTorch, plus `>=95%` accuracy for an end-to-end TensorLite CNN on 8x8 synthetic digits.

## Documentation

- [Product Requirements Document](docs/PRD.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Mathematical Foundations](docs/MATH_FOUNDATIONS.md)
- [Comprehensive Interview Guide](docs/INTERVIEW_GUIDE.md)

## License

[MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).
