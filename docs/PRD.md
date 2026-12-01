# Product Requirements Document (PRD) — TensorLite

## 1. Problem Statement
Modern deep learning frameworks (`PyTorch`, `JAX`, `TensorFlow`) abstract away reverse-mode automatic differentiation, broadcasting gradient reduction, `im2col` convolutions, and batch normalization behind C++/CUDA kernels. ML engineers and researchers need a clean, hackable, pure-NumPy implementation to master internals, verify analytical gradients against finite differences, and prototype CPU-friendly models interactively.

## 2. Core Requirements
1. **Core Autograd (`tensorlite/tensor.py`)**: Dynamic DAG `Tensor` supporting broadcasting un-reduction, `matmul`, elementwise ops, reductions (`sum`, `mean`), `reshape`, `transpose`, and topological reverse-mode `backward()`.
2. **Neural Network Modules (`tensorlite/nn.py`)**: `Module`, `Sequential`, `Linear`, `Conv2d` (`im2col`/`col2im`), `BatchNorm1d`, `BatchNorm2d` (train/eval running statistics), `Flatten`, `ReLU`, `Sigmoid`, `Tanh`, `GELU`, `Softmax`, `MSELoss`, and log-sum-exp stable `CrossEntropyLoss`.
3. **Optimizers & Data (`tensorlite/optim.py`, `tensorlite/data.py`)**: `SGD`, `Momentum`, `Adam`, `Dataset`, `DataLoader`, `Trainer`, and `.npz` model serialization (`save_checkpoint`, `load_checkpoint`).
4. **Verification (`tensorlite/gradcheck.py`, `tests/`)**: Central finite-difference `gradcheck` AND exact forward/gradient parity assertions against PyTorch (`torch` used strictly in tests/benchmarks, zero PyTorch imports in `tensorlite/`).
5. **Interactive Playground**: FastAPI + React/TypeScript visual training & optimizer-comparison playground with live decision boundaries, loss curves, and finite-difference gradient checker.
