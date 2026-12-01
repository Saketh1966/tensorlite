# Changelog

## [0.1.0] - 2026-12-01
### Added
- Pure-NumPy `Tensor` with reverse-mode topological autograd, broadcasting un-reduction, and DAG export.
- `Linear`, `im2col`/`col2im` `Conv2d`, `MaxPool2d`, `Flatten`, `BatchNorm1d`, `BatchNorm2d`, activations, and stable `CrossEntropyLoss` / `BCEWithLogitsLoss`.
- `SGD`, `Momentum`, `Adam`, `Dataset`/`DataLoader`, `.npz` safe serialization, finite-difference `gradcheck`, and interactive playground UI.
