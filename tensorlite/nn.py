"""Neural network layers, im2col Conv2d, BatchNorm1d/2d, activations, and losses in pure NumPy."""

from __future__ import annotations

from collections import OrderedDict
from typing import Iterator

import numpy as np

from tensorlite.tensor import Tensor


def _im2col(x: np.ndarray, k_h: int, k_w: int, stride: int, padding: int) -> tuple[np.ndarray, int, int]:
    n, c, h, w = x.shape
    h_out = (h + 2 * padding - k_h) // stride + 1
    w_out = (w + 2 * padding - k_w) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    cols = np.empty((n, c, k_h, k_w, h_out, w_out), dtype=x.dtype)
    for y in range(k_h):
        y_max = y + stride * h_out
        for x_i in range(k_w):
            x_max = x_i + stride * w_out
            cols[:, :, y, x_i, :, :] = x_pad[:, :, y:y_max:stride, x_i:x_max:stride]
    # Shape: (N * h_out * w_out, C * k_h * k_w)
    cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * h_out * w_out, -1)
    return cols, h_out, w_out


def _col2im(
    cols: np.ndarray,
    x_shape: tuple[int, int, int, int],
    k_h: int,
    k_w: int,
    stride: int,
    padding: int,
    h_out: int,
    w_out: int,
) -> np.ndarray:
    n, c, h, w = x_shape
    cols_reshaped = cols.reshape(n, h_out, w_out, c, k_h, k_w).transpose(0, 3, 4, 5, 1, 2)
    x_pad = np.zeros((n, c, h + 2 * padding, w + 2 * padding), dtype=cols.dtype)
    for y in range(k_h):
        y_max = y + stride * h_out
        for x_i in range(k_w):
            x_max = x_i + stride * w_out
            x_pad[:, :, y:y_max:stride, x_i:x_max:stride] += cols_reshaped[:, :, y, x_i, :, :]
    if padding == 0:
        return x_pad
    return x_pad[:, :, padding : padding + h, padding : padding + w]


class Module:
    """Base neural network module supporting parameter tracking, train/eval modes, and state dicts."""

    def __init__(self) -> None:
        self.training: bool = True

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for _, v in self.__dict__.items():
            if isinstance(v, Tensor) and v.requires_grad:
                params.append(v)
            elif isinstance(v, Module):
                params.extend(v.parameters())
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        params.extend(item.parameters())
        return params

    def named_arrays(self, prefix: str = "") -> Iterator[tuple[str, np.ndarray]]:
        for k, v in self.__dict__.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, Tensor):
                yield full, v.data
            elif isinstance(v, np.ndarray):
                yield full, v
            elif isinstance(v, Module):
                yield from v.named_arrays(full)
            elif isinstance(v, (list, tuple)):
                for idx, item in enumerate(v):
                    if isinstance(item, Module):
                        yield from item.named_arrays(f"{full}.{idx}")

    def state_dict(self) -> OrderedDict[str, np.ndarray]:
        return OrderedDict((k, v.copy()) for k, v in self.named_arrays())

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        for k, v in self.__dict__.items():
            self._load_attr(k, v, "", state)

    def _load_attr(self, name: str, obj: object, prefix: str, state: dict[str, np.ndarray]) -> None:
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(obj, Tensor) and full in state:
            obj.data = state[full].astype(obj.data.dtype, copy=True)
        elif isinstance(obj, np.ndarray) and full in state:
            setattr(self, name, state[full].copy())
        elif isinstance(obj, Module):
            for ck, cv in obj.__dict__.items():
                obj._load_attr(ck, cv, full, state)
        elif isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                if isinstance(item, Module):
                    for ck, cv in item.__dict__.items():
                        item._load_attr(ck, cv, f"{full}.{idx}", state)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def train(self, mode: bool = True) -> Module:
        self.training = mode
        for v in self.__dict__.values():
            if isinstance(v, Module):
                v.train(mode)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self.layers: list[Module] = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class Linear(Module):
    """Fully connected layer y = x @ W^T + b with Kaiming-uniform scaling."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, seed: int | None = None) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        bound = np.sqrt(2.0 / in_features)
        self.weight = Tensor(rng.normal(0.0, bound, size=(out_features, in_features)), requires_grad=True)
        self.bias = Tensor(np.zeros(out_features), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class Conv2d(Module):
    """2D Convolution layer implemented via im2col GEMM + col2im backward pass."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kh, kw)
        self.stride = stride
        self.padding = padding

        rng = np.random.default_rng(seed)
        fan_in = in_channels * kh * kw
        self.weight = Tensor(
            rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(out_channels, in_channels, kh, kw)),
            requires_grad=True,
        )
        self.bias = Tensor(np.zeros(out_channels), requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        kh, kw = self.kernel_size
        n, _, _, _ = x.shape
        x_col, h_out, w_out = _im2col(x.data, kh, kw, self.stride, self.padding)
        w_col = self.weight.data.reshape(self.out_channels, -1)  # (C_out, C_in*kh*kw)
        y_flat = x_col @ w_col.T  # (N*h_out*w_out, C_out)
        if self.bias is not None:
            y_flat = y_flat + self.bias.data
        y_data = y_flat.reshape(n, h_out, w_out, self.out_channels).transpose(0, 3, 1, 2)

        deps = (x, self.weight, self.bias) if self.bias is not None else (x, self.weight)
        req = x.requires_grad or self.weight.requires_grad
        out = Tensor(y_data, requires_grad=req, _children=deps, _op="conv2d")

        def _backward() -> None:
            if out.grad is None:
                return
            dout_flat = out.grad.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
            if self.bias is not None and self.bias.requires_grad:
                self.bias._acc_grad(dout_flat.sum(axis=0))
            if self.weight.requires_grad:
                dw_col = dout_flat.T @ x_col
                self.weight._acc_grad(dw_col.reshape(self.weight.shape))
            if x.requires_grad:
                dx_col = dout_flat @ w_col
                dx = _col2im(dx_col, x.shape, kh, kw, self.stride, self.padding, h_out, w_out)
                x._acc_grad(dx)

        out._backward = _backward
        return out


class MaxPool2d(Module):
    def __init__(self, kernel_size: int = 2, stride: int | None = None) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size

    def forward(self, x: Tensor) -> Tensor:
        n, c, h, w = x.shape
        k, s = self.kernel_size, self.stride
        h_out = (h - k) // s + 1
        w_out = (w - k) // s + 1
        out_data = np.empty((n, c, h_out, w_out), dtype=x.data.dtype)
        max_idx = np.empty((n, c, h_out, w_out, 2), dtype=np.int64)

        for i in range(h_out):
            for j in range(w_out):
                patch = x.data[:, :, i * s : i * s + k, j * s : j * s + k]
                flat = patch.reshape(n, c, -1)
                arg = np.argmax(flat, axis=-1)
                out_data[:, :, i, j] = np.take_along_axis(flat, arg[..., None], axis=-1)[..., 0]
                max_idx[:, :, i, j, 0] = i * s + arg // k
                max_idx[:, :, i, j, 1] = j * s + arg % k

        out = Tensor(out_data, requires_grad=x.requires_grad, _children=(x,), _op="maxpool2d")

        def _backward() -> None:
            if out.grad is None or not x.requires_grad:
                return
            dx = np.zeros_like(x.data)
            for i in range(h_out):
                for j in range(w_out):
                    for bi in range(n):
                        for ci in range(c):
                            ri, rj = max_idx[bi, ci, i, j]
                            dx[bi, ci, ri, rj] += out.grad[bi, ci, i, j]
            x._acc_grad(dx)

        out._backward = _backward
        return out


class Flatten(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(x.shape[0], -1)


class _BatchNormBase(Module):
    """Exact BatchNorm1d/2d with analytical backward pass and running mean/var tracking."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.gamma = Tensor(np.ones(num_features), requires_grad=True)
        self.beta = Tensor(np.zeros(num_features), requires_grad=True)
        self.running_mean = np.zeros(num_features, dtype=np.float64)
        self.running_var = np.ones(num_features, dtype=np.float64)

    def _reduce_axes(self, ndim: int) -> tuple[int, ...]:
        raise NotImplementedError

    def _bcast_shape(self, ndim: int) -> tuple[int, ...]:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        axes = self._reduce_axes(x.ndim)
        bshape = self._bcast_shape(x.ndim)
        m = x.data.size // self.num_features

        if self.training:
            mean = x.data.mean(axis=axes, keepdims=True)
            var = x.data.var(axis=axes, keepdims=True)
            unbiased_var = var * (m / max(1, m - 1))
            self.running_mean = (1.0 - self.momentum) * self.running_mean + self.momentum * mean.reshape(-1)
            self.running_var = (1.0 - self.momentum) * self.running_var + self.momentum * unbiased_var.reshape(-1)
        else:
            mean = self.running_mean.reshape(bshape)
            var = self.running_var.reshape(bshape)

        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x.data - mean) * inv_std
        gamma_b = self.gamma.data.reshape(bshape)
        beta_b = self.beta.data.reshape(bshape)
        out_data = gamma_b * x_hat + beta_b

        out = Tensor(out_data, requires_grad=x.requires_grad or self.gamma.requires_grad, _children=(x, self.gamma, self.beta), _op="batchnorm")

        def _backward() -> None:
            if out.grad is None:
                return
            dy = out.grad
            if self.gamma.requires_grad:
                self.gamma._acc_grad(np.sum(dy * x_hat, axis=axes))
            if self.beta.requires_grad:
                self.beta._acc_grad(np.sum(dy, axis=axes))
            if x.requires_grad:
                sum_dy = np.sum(dy, axis=axes, keepdims=True)
                sum_dy_xhat = np.sum(dy * x_hat, axis=axes, keepdims=True)
                dx = (gamma_b * inv_std / m) * (m * dy - sum_dy - x_hat * sum_dy_xhat)
                x._acc_grad(dx)

        out._backward = _backward
        return out


class BatchNorm1d(_BatchNormBase):
    def _reduce_axes(self, ndim: int) -> tuple[int, ...]:
        return (0,)

    def _bcast_shape(self, ndim: int) -> tuple[int, ...]:
        return (1, self.num_features)


class BatchNorm2d(_BatchNormBase):
    def _reduce_axes(self, ndim: int) -> tuple[int, ...]:
        return (0, 2, 3)

    def _bcast_shape(self, ndim: int) -> tuple[int, ...]:
        return (1, self.num_features, 1, 1)


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: Tensor) -> Tensor:
        return x.leaky_relu(self.negative_slope)


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.gelu()


class Softmax(Module):
    def __init__(self, axis: int = -1) -> None:
        super().__init__()
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        return x.softmax(axis=self.axis)


class MSELoss(Module):
    def forward(self, pred: Tensor, target: Tensor | np.ndarray) -> Tensor:
        t = target if isinstance(target, Tensor) else Tensor(target, dtype=pred.dtype)
        return ((pred - t) ** 2).mean()


class CrossEntropyLoss(Module):
    """Numerically stable log-softmax negative log-likelihood loss."""

    def forward(self, logits: Tensor, targets: np.ndarray | list[int]) -> Tensor:
        y = np.asarray(targets, dtype=np.int64)
        n = logits.shape[0]
        lsm = logits.log_softmax(axis=-1)
        one_hot = np.zeros_like(logits.data)
        one_hot[np.arange(n), y] = 1.0
        return -(lsm * Tensor(one_hot, dtype=logits.dtype)).sum() * (1.0 / n)


class BCEWithLogitsLoss(Module):
    def forward(self, logits: Tensor, targets: Tensor | np.ndarray) -> Tensor:
        t = targets.data if isinstance(targets, Tensor) else np.asarray(targets, dtype=logits.dtype)
        # Stable BCE: max(z, 0) - z*t + log(1 + exp(-|z|))
        z = logits.data
        loss_val = np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z)))
        out = Tensor(loss_val.mean(), requires_grad=logits.requires_grad, _children=(logits,), _op="bce_logits")

        def _backward() -> None:
            if out.grad is not None and logits.requires_grad:
                sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
                logits._acc_grad(out.grad * (sig - t) / z.size)

        out._backward = _backward
        return out
