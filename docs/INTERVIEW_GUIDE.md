# Interview Preparation Guide — TensorLite

## 1. Beginner-Level Explanation
**TensorLite** rebuilds the heart of PyTorch using only Python and NumPy. Every `Tensor` remembers the operation that created it and its parent tensors. When you call `loss.backward()`, TensorLite walks that graph in reverse topological order and applies the chain rule—computing exact gradients for `Linear`, `Conv2d` (`im2col`), `BatchNorm2d`, `GELU`, and `CrossEntropyLoss`—then updates weights using `SGD`, `Momentum`, or `Adam`.

## 2. Core Engineering & Mathematical Concepts
- **Reverse-Mode Autograd & Topological Sort (`tensor.py`)**: Ensures every downstream child accumulates gradients before a parent node computes its local VJP, handling diamond/skip connections cleanly without double-visiting.
- **Broadcasting Un-Reduction (`unbroadcast`)**: Sums gradients over extra leading dimensions and size-1 broadcasted axes so shapes match parameters during `X @ W + b`.
- **Vectorized `im2col` / `col2im` Convolutions (`nn.py`)**: Unfolds image patches into matrix columns so `Conv2d` executes via single NumPy BLAS `@` GEMM instead of slow nested Python pixel loops.
- **Analytical `BatchNorm` Backward Pass**: Differentiates through both batch mean $\mu_B$ and batch variance $\sigma_B^2$ in a single vectorized closed-form expression, while maintaining exponential moving averages for `eval()` inference.
- **Central Finite-Difference Gradcheck**: $\frac{f(x + \epsilon) - f(x - \epsilon)}{2\epsilon}$ achieves $O(\epsilon^2)$ truncation error, catching subtle sign or scaling bugs immediately.

## 3. 30+ Interview Questions (Summary Highlights)
1. **Why does reverse-mode AD beat forward-mode AD for neural networks?** Neural networks map millions of parameters to a scalar loss ($\mathbb{R}^N \to \mathbb{R}$); reverse-mode computes all $N$ parameter derivatives in a single backward pass, whereas forward-mode would require $N$ passes.
2. **How does `BatchNorm` behave differently in `train()` vs `eval()`?** Training uses mini-batch statistics and updates `running_mean`/`running_var`; evaluation normalizes with frozen running statistics for deterministic single-sample inference.
3. **Why subtract `max(logits)` in `log_softmax`?** Prevents `exp(z)` floating-point overflow (`inf`/`nan`) while being mathematically invariant: $\log\frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \log\frac{e^{z_i}}{\sum_j e^{z_j}}$.
4. **Why does `im2col` speed up NumPy `Conv2d`?** It converts sliding 4D convolutions into contiguous 2D matrix multiplication, leveraging NumPy's optimized C/Fortran BLAS routines.
5. **Why save checkpoints in `.npz` with `allow_pickle=False`?** Prevents arbitrary Python code execution vulnerabilities associated with `pickle` deserialization.

## 4. Two-Minute Explanation
> "I built **TensorLite**, a from-scratch deep learning framework in pure NumPy—using zero PyTorch or TensorFlow in the core library. It implements a dynamic `Tensor` autograd DAG with broadcasting un-reduction, topological `backward()`, `Linear`, `im2col`/`col2im` `Conv2d`, `MaxPool2d`, `BatchNorm1d`/`2d` with `train()`/`eval()` running stats, numerically stable `CrossEntropyLoss`, `SGD`/`Momentum`/`Adam`, `DataLoader`, `.npz` serialization, and an interactive FastAPI + React training playground. In verification tests, analytical gradients match central finite differences to `<1e-6` and match PyTorch `float64` reference gradients on `Conv2d -> BatchNorm2d -> Linear` to `1e-6`, reaching 100% accuracy on 3-class spirals in 242 ms."

## 5. Truthful Resume Bullets
- Engineered **TensorLite**, a pure-NumPy deep learning framework (autograd DAG, broadcasting un-reduction, `im2col` `Conv2d`, `BatchNorm1d/2d`, `Adam`, `DataLoader`, `.npz` serialization) with zero PyTorch/TF core dependencies.
- Verified exact forward (`atol=1e-7`) and gradient (`atol=1e-6`) parity against PyTorch on `Conv2d -> BatchNorm2d -> Linear -> CrossEntropyLoss` and central finite-difference `gradcheck`.
- Built an interactive React/FastAPI playground with live 2D spiral decision boundaries, achieving **100% accuracy in 241.96 ms** (40 epochs), matching PyTorch CPU throughput (`247.21 ms`).
