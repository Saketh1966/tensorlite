"""TensorLite: Pure-NumPy reverse-mode automatic differentiation engine."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np


def _ensure_array(val: Any, dtype: np.dtype | type = np.float64) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val.astype(dtype, copy=False) if not np.issubdtype(val.dtype, np.floating) else val
    return np.asarray(val, dtype=dtype)


def unbroadcast(grad: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Sum out broadcasted axes so `grad` matches `target_shape`."""
    if grad.shape == target_shape:
        return grad
    # Sum extra leading dimensions
    while grad.ndim > len(target_shape):
        grad = grad.sum(axis=0)
    # Sum axes where target_shape had size 1
    for axis, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(target_shape)


class Tensor:
    """Multi-dimensional array supporting dynamic computational graphs & reverse-mode autograd."""

    def __init__(
        self,
        data: Any,
        requires_grad: bool = False,
        _children: Iterable[Tensor] = (),
        _op: str = "",
        dtype: np.dtype | type = np.float64,
    ) -> None:
        self.data: np.ndarray = _ensure_array(data, dtype=dtype)
        self.requires_grad: bool = bool(requires_grad)
        self.grad: np.ndarray | None = None
        self._backward: Callable[[], None] = lambda: None
        self._prev: set[Tensor] = set(_children)
        self._op: str = _op

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def size(self) -> int:
        return self.data.size

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, op='{self._op}', requires_grad={self.requires_grad})"

    def zero_grad(self) -> None:
        self.grad = None

    def _acc_grad(self, g: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g_matched = unbroadcast(np.asarray(g, dtype=self.data.dtype), self.data.shape)
        if self.grad is None:
            self.grad = g_matched.copy()
        else:
            self.grad = self.grad + g_matched

    def backward(self, grad: np.ndarray | float | None = None) -> None:
        """Execute reverse topological traversal from this tensor through its DAG."""
        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: Tensor) -> None:
            nid = id(node)
            if nid not in visited:
                visited.add(nid)
                for parent in node._prev:
                    build(parent)
                topo.append(node)

        build(self)
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("backward() requires explicit gradient for non-scalar Tensors.")
            self.grad = np.ones_like(self.data)
        else:
            self.grad = np.asarray(grad, dtype=self.data.dtype).reshape(self.data.shape)

        for node in reversed(topo):
            node._backward()

    def export_graph(self) -> dict[str, Any]:
        """Serialize the computational DAG for visualization or inspection."""
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, str]] = []
        visited: set[int] = set()

        def walk(t: Tensor) -> None:
            tid = id(t)
            if tid in visited:
                return
            visited.add(tid)
            nodes.append(
                {
                    "id": str(tid),
                    "op": t._op or "leaf",
                    "shape": list(t.shape),
                    "requires_grad": t.requires_grad,
                    "norm": round(float(np.linalg.norm(t.data)), 5),
                    "grad_norm": round(float(np.linalg.norm(t.grad)), 5) if t.grad is not None else None,
                }
            )
            for p in t._prev:
                edges.append({"source": str(id(p)), "target": str(tid)})
                walk(p)

        walk(self)
        return {"nodes": nodes, "edges": edges}

    # ---- Arithmetic & Broadcasting Operations ----

    def __add__(self, other: Tensor | float | np.ndarray) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.data.dtype)
        out = Tensor(self.data + other_t.data, self.requires_grad or other_t.requires_grad, (self, other_t), "+")

        def _backward() -> None:
            if out.grad is None:
                return
            self._acc_grad(out.grad)
            other_t._acc_grad(out.grad)

        out._backward = _backward
        return out

    def __radd__(self, other: Any) -> Tensor:
        return self + other

    def __neg__(self) -> Tensor:
        out = Tensor(-self.data, self.requires_grad, (self,), "neg")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other: Tensor | float | np.ndarray) -> Tensor:
        return self + (-other if isinstance(other, Tensor) else Tensor(-np.asarray(other, dtype=self.data.dtype)))

    def __rsub__(self, other: Any) -> Tensor:
        return Tensor(other, dtype=self.data.dtype) - self

    def __mul__(self, other: Tensor | float | np.ndarray) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.data.dtype)
        out = Tensor(self.data * other_t.data, self.requires_grad or other_t.requires_grad, (self, other_t), "*")

        def _backward() -> None:
            if out.grad is None:
                return
            self._acc_grad(out.grad * other_t.data)
            other_t._acc_grad(out.grad * self.data)

        out._backward = _backward
        return out

    def __rmul__(self, other: Any) -> Tensor:
        return self * other

    def __truediv__(self, other: Tensor | float | np.ndarray) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.data.dtype)
        out = Tensor(self.data / other_t.data, self.requires_grad or other_t.requires_grad, (self, other_t), "/")

        def _backward() -> None:
            if out.grad is None:
                return
            self._acc_grad(out.grad / other_t.data)
            other_t._acc_grad(-out.grad * self.data / (other_t.data ** 2))

        out._backward = _backward
        return out

    def __rtruediv__(self, other: Any) -> Tensor:
        return Tensor(other, dtype=self.data.dtype) / self

    def __pow__(self, power: float | int) -> Tensor:
        out = Tensor(self.data ** power, self.requires_grad, (self,), f"**{power}")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * power * (self.data ** (power - 1)))

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor | np.ndarray) -> Tensor:
        other_t = other if isinstance(other, Tensor) else Tensor(other, dtype=self.data.dtype)
        out = Tensor(self.data @ other_t.data, self.requires_grad or other_t.requires_grad, (self, other_t), "@")

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._acc_grad(out.grad @ np.swapaxes(other_t.data, -1, -2))
            if other_t.requires_grad:
                other_t._acc_grad(np.swapaxes(self.data, -1, -2) @ out.grad)

        out._backward = _backward
        return out

    # ---- Shape & Reduction Operations ----

    def reshape(self, *shape: int) -> Tensor:
        new_shape = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
        orig_shape = self.data.shape
        out = Tensor(self.data.reshape(new_shape), self.requires_grad, (self,), "reshape")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad.reshape(orig_shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> Tensor:
        perm = axes if axes else tuple(reversed(range(self.data.ndim)))
        inv_perm = tuple(int(i) for i in np.argsort(perm))
        out = Tensor(np.transpose(self.data, perm), self.requires_grad, (self,), "transpose")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(np.transpose(out.grad, inv_perm))

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), self.requires_grad, (self,), "sum")

        def _backward() -> None:
            if out.grad is None:
                return
            g = out.grad
            if axis is not None and not keepdims:
                axes_tuple = (axis,) if isinstance(axis, int) else tuple(sorted(ax % self.ndim for ax in axis))
                for ax in axes_tuple:
                    g = np.expand_dims(g, axis=ax)
            self._acc_grad(np.broadcast_to(g, self.data.shape))

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        count = self.data.size if axis is None else (
            self.data.shape[axis] if isinstance(axis, int) else int(np.prod([self.data.shape[a] for a in axis]))
        )
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    # ---- Nonlinear Activations & Math ----

    def relu(self) -> Tensor:
        mask = self.data > 0
        out = Tensor(np.where(mask, self.data, 0.0), self.requires_grad, (self,), "relu")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * mask)

        out._backward = _backward
        return out

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        mask = self.data > 0
        out = Tensor(np.where(mask, self.data, negative_slope * self.data), self.requires_grad, (self,), "leaky_relu")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * np.where(mask, 1.0, negative_slope))

        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        sig = np.where(
            self.data >= 0,
            1.0 / (1.0 + np.exp(-np.clip(self.data, -60, 60))),
            np.exp(np.clip(self.data, -60, 60)) / (1.0 + np.exp(np.clip(self.data, -60, 60))),
        )
        out = Tensor(sig, self.requires_grad, (self,), "sigmoid")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * sig * (1.0 - sig))

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        t = np.tanh(self.data)
        out = Tensor(t, self.requires_grad, (self,), "tanh")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * (1.0 - t ** 2))

        out._backward = _backward
        return out

    def gelu(self) -> Tensor:
        """Tanh-approximated GELU activation matching PyTorch approximate='tanh'."""
        c = math.sqrt(2.0 / math.pi)
        x = self.data
        inner = c * (x + 0.044715 * (x ** 3))
        th = np.tanh(inner)
        y = 0.5 * x * (1.0 + th)
        out = Tensor(y, self.requires_grad, (self,), "gelu")

        def _backward() -> None:
            if out.grad is not None:
                sech2 = 1.0 - th ** 2
                d_inner = c * (1.0 + 3.0 * 0.044715 * (x ** 2))
                grad_x = 0.5 * (1.0 + th) + 0.5 * x * sech2 * d_inner
                self._acc_grad(out.grad * grad_x)

        out._backward = _backward
        return out

    def exp(self) -> Tensor:
        e = np.exp(np.clip(self.data, -60.0, 60.0))
        out = Tensor(e, self.requires_grad, (self,), "exp")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad * e)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        safe = np.maximum(self.data, 1e-12)
        out = Tensor(np.log(safe), self.requires_grad, (self,), "log")

        def _backward() -> None:
            if out.grad is not None:
                self._acc_grad(out.grad / safe)

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=axis, keepdims=True)
        out = Tensor(probs, self.requires_grad, (self,), "softmax")

        def _backward() -> None:
            if out.grad is not None:
                dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
                self._acc_grad(probs * (out.grad - dot))

        out._backward = _backward
        return out

    def log_softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
        lsm = shifted - lse
        out = Tensor(lsm, self.requires_grad, (self,), "log_softmax")

        def _backward() -> None:
            if out.grad is not None:
                probs = np.exp(lsm)
                self._acc_grad(out.grad - probs * np.sum(out.grad, axis=axis, keepdims=True))

        out._backward = _backward
        return out
