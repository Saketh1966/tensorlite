# System Architecture — TensorLite

```text
User Model / Interactive Playground (React + TypeScript)
        │
        ▼
FastAPI Playground API (tensorlite/server.py)
        │
        ▼
TensorLite Pure-NumPy Core (Zero PyTorch/TF dependencies)
  ├── tensorlite/tensor.py     -> Tensor, Dynamic DAG, _unbroadcast(), topological backward()
  ├── tensorlite/nn.py         -> Module, Linear, Conv2d (im2col), BatchNorm1d/2d, Activations, Losses
  ├── tensorlite/optim.py      -> SGD, Momentum, Adam (bias-corrected moments)
  ├── tensorlite/data.py       -> Dataset, TensorDataset, DataLoader, spiral/moons/digits generators
  ├── tensorlite/gradcheck.py  -> Central finite-difference Jacobian checker
  └── tensorlite/serialize.py  -> Safe .npz state_dict save/load
        │
        ▼
Verification & Parity Suite (tests/ + benchmarks/)
  ├── Analytical vs Central Finite-Difference Gradcheck
  └── PyTorch Reference Parity & Throughput Benchmarks
```
