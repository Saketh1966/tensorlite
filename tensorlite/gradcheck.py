"""Numerical finite-difference gradient verification."""

from __future__ import annotations

from typing import Callable

import numpy as np

from tensorlite.tensor import Tensor


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: tuple[Tensor, ...] | list[Tensor],
    eps: float = 1e-5,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict:
    """Compare analytical autograd gradients against central finite differences (f(x+e)-f(x-e))/(2e)."""
    for t in inputs:
        t.zero_grad()

    out = fn(*inputs)
    loss = out.sum() if out.size > 1 else out
    loss.backward()

    max_abs_err = 0.0
    max_rel_err = 0.0
    checked_params = 0

    for t in inputs:
        if not t.requires_grad:
            continue
        assert t.grad is not None, "Expected non-None analytical gradient"
        ana = t.grad.copy()
        num = np.zeros_like(t.data)

        flat_data = t.data.reshape(-1)
        flat_num = num.reshape(-1)
        for idx in range(flat_data.size):
            orig = flat_data[idx]
            flat_data[idx] = orig + eps
            p_out = fn(*inputs)
            f_pos = float(p_out.data.sum())

            flat_data[idx] = orig - eps
            n_out = fn(*inputs)
            f_neg = float(n_out.data.sum())

            flat_data[idx] = orig
            flat_num[idx] = (f_pos - f_neg) / (2.0 * eps)

        abs_err = float(np.max(np.abs(ana - num)))
        denom = np.maximum(1e-8, np.abs(ana) + np.abs(num))
        rel_err = float(np.max(np.abs(ana - num) / denom))
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)
        checked_params += t.size

        if not np.allclose(ana, num, rtol=rtol, atol=atol):
            raise AssertionError(
                f"Gradcheck failed: max_abs_err={abs_err:.3e}, max_rel_err={rel_err:.3e}"
            )

    return {
        "passed": True,
        "checked_elements": checked_params,
        "max_abs_error": round(max_abs_err, 10),
        "max_rel_error": round(max_rel_err, 10),
    }
