"""Precision and software FP8 E4M3 quantization utilities for wreath_v12.

Compatible with CPU and Apple MPS devices, supporting float32, bfloat16, and
simulated IEEE FP8 E4M3 (`fp8_sim`) with Straight-Through Estimator (STE)
gradients and branchless tensor operations (zero `.any()` CPU-GPU syncs).
"""

from __future__ import annotations

from typing import Literal

import torch

PrecisionMode = Literal["fp32", "bf16", "fp8_sim"]

_FP8_E4M3_MAX = 448.0
_FP8_E4M3_MIN_EXP = -6.0
_FP8_E4M3_SUBNORMAL_CLAMP = 2.0 ** -10
_FP8_E4M3_ZERO_THRESH = 1e-12


def _quantize_fp8_e4m3_raw(x: torch.Tensor) -> torch.Tensor:
    """Branchless IEEE FP8 E4M3 grid projection preserving NaNs and +/-448 saturation."""
    xf = x.float()
    is_nan = torch.isnan(xf)
    nonzero = xf.abs() > _FP8_E4M3_ZERO_THRESH
    ax = torch.where(is_nan, torch.zeros_like(xf), xf.abs()).clamp(max=_FP8_E4M3_MAX)
    exp = torch.floor(torch.log2(ax.clamp(min=_FP8_E4M3_SUBNORMAL_CLAMP))).clamp(
        min=_FP8_E4M3_MIN_EXP
    )
    step = torch.pow(2.0, exp - 3.0)
    q_mag = torch.round(ax / step) * step
    q = torch.where(nonzero, torch.sign(xf) * q_mag, torch.zeros_like(xf))
    q = torch.where(is_nan, xf, q)
    return q.to(x.dtype)


class _FP8E4M3STE(torch.autograd.Function):
    """Straight-through estimator avoiding `inf - inf = NaN` in backward/forward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return _quantize_fp8_e4m3_raw(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def quantize_fp8_e4m3(x: torch.Tensor, use_ste: bool = True) -> torch.Tensor:
    """Quantizes `x` to the IEEE FP8 E4M3 representable grid.

    - Max finite magnitude: 448.0 (saturating clamp for +/-inf).
    - Minimum normal exponent: -6; subnormal quantum: 2^-9.
    - NaN values are preserved rather than zeroed.
    - Branchless `torch.where` implementation with zero CPU-GPU syncs.
    - When `use_ste` is True and gradients are tracked, passes identity STE
      gradients in backward.
    """
    if use_ste and torch.is_grad_enabled() and x.requires_grad:
        return _FP8E4M3STE.apply(x)
    return _quantize_fp8_e4m3_raw(x)


def fp8_matmul(a: torch.Tensor, b: torch.Tensor, use_ste: bool = True) -> torch.Tensor:
    """Quantizes both operands to FP8 E4M3, accumulates in float32, and quantizes output."""
    qa = quantize_fp8_e4m3(a, use_ste=use_ste)
    qb = quantize_fp8_e4m3(b, use_ste=use_ste)
    prod = torch.matmul(qa.float(), qb.float()).to(a.dtype)
    return quantize_fp8_e4m3(prod, use_ste=use_ste)


def cast_precision(
    x: torch.Tensor, precision: str = "fp32", use_ste: bool = True
) -> torch.Tensor:
    """Casts or quantizes `x` according to `precision` ('fp32', 'bf16', 'fp8_sim')."""
    if precision == "fp32":
        return x.float()
    if precision == "bf16":
        return x.to(torch.bfloat16)
    if precision == "fp8_sim":
        return quantize_fp8_e4m3(x, use_ste=use_ste)
    raise ValueError(
        f"Unknown precision: {precision!r}. Expected 'fp32', 'bf16', or 'fp8_sim'."
    )
