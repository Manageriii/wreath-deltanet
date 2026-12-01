"""Modular Dual-Gear Wreath-DeltaNet linear layer and configuration (wreath_v12).

Supports exact `exp9d_baseline` reproduction alongside independently toggleable
fixes for all 7 Survey-1 regressions:
  1. 2-reflection Householder Swap-Box (`G = H_2 H_1`) with `hb in (0, 2)` unbounded
     by `wreath_swap_gate`.
  2. Clock-dial angle span `1.15 * pi * tanh(...)` unbounded by `wreath_clk_gate`.
  3. Upper `1.0` dead-zone on `alpha` decay (or `alpha=1` on Wreath heads).
  4. Un-smeared Worker 1 / Wreath projections (`use_conv_in_wreath=False`) and
     op-boundary-aware chunk snapping (`snap_mode="op_boundary"`).
  5. Alternating layer specialization (`wreath_layers=(2,)` vs `(1, 2)`).
  6. Prime-Power CRT `(4, 3)` dials, `ortho_valley`, `addr_deadzone` + `addr_valley`,
     `swap_reg_weight=1.0`, and `PAD_ID` masking in regularization & scans.
  7. Decoupled Swap vs CRT Clock memory (`dedicated_crt_dials` / `split_norm_s`),
     plus `pos_encoding` and `probe_loss_balancing` config options.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from wreath_v12.quantization import cast_precision, fp8_matmul, quantize_fp8_e4m3


# =====================================================================
# 1. Shared Primitives (Gates, Snapping, SwiGLU)
# =====================================================================
def apply_deadzone_gate(
    raw_u: torch.Tensor, zone: float = 0.05, active: bool = True
) -> torch.Tensor:
    """Symmetric dead-zone gate: < zone -> 0.0, > 1 - zone -> 1.0."""
    b = torch.sigmoid(raw_u)
    if not active or zone <= 0.0:
        return b
    denom = max(1e-6, 1.0 - 2.0 * zone)
    return torch.clamp((b - zone) / denom, 0.0, 1.0)


def apply_alpha_gate(
    raw_alpha: torch.Tensor,
    zone: float = 0.05,
    mode: str = "upper",
) -> torch.Tensor:
    """Computes retention gate `alpha` with selectable dead-zone behavior."""
    b = torch.sigmoid(raw_alpha)
    if mode == "none" or zone <= 0.0:
        return b
    if mode == "upper":
        denom = max(1e-6, 1.0 - zone)
        return torch.clamp(b / denom, 0.0, 1.0)
    if mode == "symmetric":
        denom = max(1e-6, 1.0 - 2.0 * zone)
        return torch.clamp((b - zone) / denom, 0.0, 1.0)
    raise ValueError(f"Unknown alpha_deadzone_mode: {mode!r}")


def apply_address_deadzone(
    k_norm: torch.Tensor,
    active: bool = True,
    hard_snap: bool = False,
    thresh: float = 0.20,
) -> torch.Tensor:
    """Zeros small key/query components below `thresh` and renormalizes safely."""
    if not active or thresh <= 0.0:
        return k_norm
    trimmed = torch.where(k_norm.abs() < thresh, torch.zeros_like(k_norm), k_norm)
    norm = trimmed.norm(dim=-1, keepdim=True)
    # Fallback to original unit vector where all entries were zeroed to avoid NaN/0
    has_nonzero = norm > 1e-6
    k_clean = torch.where(has_nonzero, trimmed / norm.clamp(min=1e-6), k_norm)
    if not hard_snap:
        return k_clean
    max_val, max_idx = k_clean.abs().max(dim=-1, keepdim=True)
    signs = torch.gather(k_clean.sign(), -1, max_idx)
    one_hot = (
        F.one_hot(max_idx.squeeze(-1), num_classes=k_norm.shape[-1]).to(k_clean.dtype)
        * signs
    )
    is_sharp = (max_val >= 0.70).to(k_clean.dtype)
    hard = is_sharp * one_hot + (1.0 - is_sharp) * k_clean
    return hard - k_clean.detach() + k_clean


def snap_to_exact_signed_perm(U: torch.Tensor) -> torch.Tensor:
    """Projects [..., d, d] matrices onto the nearest signed permutation matrix {-1, 0, +1}."""
    orig_shape = U.shape
    orig_dtype = U.dtype
    d = orig_shape[-1]
    U_flat = U.reshape(-1, d, d).float()
    B = U_flat.shape[0]
    if B == 0:
        return U
    out = torch.zeros_like(U_flat)
    work = U_flat.abs().clone()
    signs = torch.where(U_flat >= 0, 1.0, -1.0)
    ar = torch.arange(B, device=U.device)
    for _ in range(d):
        idx = work.view(B, -1).argmax(dim=-1)
        r, c = idx // d, idx % d
        out[ar, r, c] = signs[ar, r, c]
        work[ar, r, :] = -1.0
        work[ar, :, c] = -1.0
    out = out.reshape(orig_shape).to(orig_dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def snap_to_exact_unsigned_perm(U: torch.Tensor) -> torch.Tensor:
    """Projects [..., d, d] matrices onto the nearest unsigned permutation matrix {0, +1}."""
    orig_shape = U.shape
    orig_dtype = U.dtype
    d = orig_shape[-1]
    U_flat = U.reshape(-1, d, d).float()
    B = U_flat.shape[0]
    if B == 0:
        return U
    out = torch.zeros_like(U_flat)
    work = U_flat.clone()
    ar = torch.arange(B, device=U.device)
    for _ in range(d):
        idx = work.view(B, -1).argmax(dim=-1)
        r, c = idx // d, idx % d
        out[ar, r, c] = 1.0
        work[ar, r, :] = -1e9
        work[ar, :, c] = -1e9
    out = out.reshape(orig_shape).to(orig_dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def snap_to_orthogonal(U: torch.Tensor) -> torch.Tensor:
    """Polar orthogonal projection of [..., d, d] onto O(d) via Newton-Schulz."""
    d = U.shape[-1]
    u32 = U.float()
    norm = u32.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    max_s = (norm / math.sqrt(float(d))).clamp(min=1.0)
    X = u32 / max_s
    eye = torch.eye(d, device=U.device, dtype=torch.float32)
    for _ in range(5):
        X = 0.5 * torch.matmul(X, 3.0 * eye - torch.matmul(X.transpose(-1, -2), X))
    out = X.to(U.dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


def rot2d(theta: torch.Tensor) -> torch.Tensor:
    """Builds 2x2 SO(2) rotation matrices from angles `theta` of shape `[...]`."""
    c = torch.cos(theta)
    s = torch.sin(theta)
    return torch.stack(
        [torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2
    )


def snap_rot2d_m(U: torch.Tensor, M: int = 12) -> torch.Tensor:
    """Projects [..., 2, 2] matrices onto the nearest exact M-tick SO(2) rotation."""
    sin_e = 0.5 * (U[..., 1, 0] - U[..., 0, 1])
    cos_e = 0.5 * (U[..., 0, 0] + U[..., 1, 1])
    ang = torch.atan2(sin_e.float(), cos_e.float())
    step = 2.0 * math.pi / float(M)
    ang_s = torch.round(ang / step) * step
    out = rot2d(ang_s).to(U.dtype)
    if U.requires_grad and torch.is_grad_enabled():
        return U + (out - U).detach()
    return out


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block matching exp8/exp9d dimensions."""

    def __init__(self, d_model: int, mult: float = 2.5):
        super().__init__()
        hid = int(d_model * mult)
        self.w12 = nn.Linear(d_model, 2 * hid, bias=False)
        self.w3 = nn.Linear(hid, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


# =====================================================================
# 2. WreathConfig with Modes, Presets, and All 7 Defect Toggles
# =====================================================================
_MODE_PRESETS: dict[str, dict[str, Any]] = {
    "reflection_crt": {
        "use_wreath": True,
        "n_wreath_heads": 2,
        "d_rot": 4,
        "n_reflections": 2,
        "bound_hb_by_gate": False,
        "max_clk_angle": 1.15 * math.pi,
        "bound_clk_by_gate": False,
        "alpha_deadzone": 0.05,
        "alpha_deadzone_mode": "upper",
        "wreath_alpha_one": False,
        "alpha_init_bias": 2.0,
        "beta_deadzone": 0.05,
        "beta_init_bias": -1.5,
        "use_conv_in_wreath": False,
        "use_conv_in_gates": False,
        "snap_chunk_size": None,
        "snap_mode": "op_boundary",
        "snap_boundary_token_ids": (10,),
        "alternating_layers": True,
        "wreath_layers": None,
        "clock_moduli": (4, 3),
        "use_ortho_valley": True,
        "reg_mask_pad": True,
        "swap_reg_weight": 1.0,
        "addr_deadzone": 0.20,
        "addr_hard_snap": False,
        "use_addr_valley": True,
        "decoupled_clock_channel": True,
        "clock_state_mode": "dedicated_crt_dials",
        "pos_encoding": "rope",
        "rope_base": 10000.0,
        "rope_scale": 1.0,
        "attn_window": None,
        "use_abs_pos_emb": False,
        "max_pos_emb": 512,
        "enable_probes": True,
        "probe_loss_balancing": "per_op_token",
        "use_chunk_parallel_scan": True,
        "scan_chunk_size": 16,
    },
    "exp9d_baseline": {
        "use_wreath": True,
        "n_wreath_heads": 2,
        "d_rot": 4,
        "n_reflections": 1,
        "bound_hb_by_gate": True,
        "max_clk_angle": 0.5 * math.pi,
        "bound_clk_by_gate": True,
        "alpha_deadzone": 0.0,
        "alpha_deadzone_mode": "none",
        "wreath_alpha_one": False,
        "alpha_init_bias": 2.0,
        "beta_deadzone": 0.05,
        "beta_init_bias": -1.5,
        "use_conv_in_wreath": True,
        "use_conv_in_gates": True,
        "snap_chunk_size": None,
        "snap_mode": "token",
        "snap_boundary_token_ids": (10,),
        "alternating_layers": False,
        "wreath_layers": None,
        "clock_moduli": (12,),
        "use_ortho_valley": False,
        "reg_mask_pad": False,
        "swap_reg_weight": 0.25,
        "addr_deadzone": 0.0,
        "addr_hard_snap": False,
        "use_addr_valley": False,
        "decoupled_clock_channel": False,
        "clock_state_mode": "entangled_s",
        "pos_encoding": "rope",
        "rope_base": 10000.0,
        "rope_scale": 1.0,
        "attn_window": None,
        "use_abs_pos_emb": False,
        "max_pos_emb": 512,
        "enable_probes": True,
        "probe_loss_balancing": "per_item",
        "use_chunk_parallel_scan": False,
        "scan_chunk_size": 16,
    },
    "deltanet": {
        "use_wreath": False,
        "n_wreath_heads": 0,
        "d_rot": 4,
        "n_reflections": 1,
        "bound_hb_by_gate": False,
        "max_clk_angle": 1.15 * math.pi,
        "bound_clk_by_gate": False,
        "alpha_deadzone": 0.0,
        "alpha_deadzone_mode": "none",
        "wreath_alpha_one": False,
        "alpha_init_bias": 2.0,
        "beta_deadzone": 0.0,
        "beta_init_bias": -1.5,
        "use_conv_in_wreath": False,
        "use_conv_in_gates": False,
        "snap_chunk_size": None,
        "snap_mode": "op_boundary",
        "snap_boundary_token_ids": (10,),
        "alternating_layers": False,
        "wreath_layers": None,
        "clock_moduli": (4, 3),
        "use_ortho_valley": False,
        "reg_mask_pad": True,
        "swap_reg_weight": 0.0,
        "addr_deadzone": 0.0,
        "addr_hard_snap": False,
        "use_addr_valley": False,
        "decoupled_clock_channel": False,
        "clock_state_mode": "entangled_s",
        "pos_encoding": "rope",
        "rope_base": 10000.0,
        "rope_scale": 1.0,
        "attn_window": None,
        "use_abs_pos_emb": False,
        "max_pos_emb": 512,
        "enable_probes": True,
        "probe_loss_balancing": "per_op_token",
        "use_chunk_parallel_scan": True,
        "scan_chunk_size": 16,
    },
}


@dataclass(init=False)
class WreathConfig:
    """Unified configuration for `WreathLinearLayer` and `Hybrid3to1WreathLM`."""

    # Core dimensions & precision
    d_model: int = 192
    n_heads: int = 8
    n_wreath_heads: int = 2
    d_rot: int = 4
    mlp_mult: float = 2.5
    vocab_size: int = 23
    pad_token_id: int = 0
    precision: Literal["fp32", "bf16", "fp8_sim"] = "fp32"
    active_gate_init: bool = True

    # Mode preset
    wreath_mode: str = "reflection_crt"

    # Defect 1: Householder Swap-Box reflections & gate bounding
    n_reflections: int = 2
    bound_hb_by_gate: bool = False

    # Defect 2: Clock angle span & gate bounding
    max_clk_angle: float = 1.15 * math.pi
    bound_clk_by_gate: bool = False

    # Defect 3: Contractive alpha decay & beta dead-zone
    alpha_deadzone: float = 0.05
    alpha_deadzone_mode: str = "upper"
    wreath_alpha_one: bool = False
    alpha_init_bias: float = 2.0
    beta_deadzone: float = 0.05
    beta_init_bias: float = -1.5

    # Defect 4: Conv1d smear & op-boundary snapping
    use_conv_in_wreath: bool = False
    use_conv_in_gates: bool = False
    snap_chunk_size: int | None = None
    snap_mode: str = "op_boundary"
    snap_boundary_token_ids: tuple[int, ...] = (10,)

    # Defect 5: Alternating layer specialization
    use_wreath: bool = True
    alternating_layers: bool = True
    wreath_layers: tuple[int, ...] | None = None

    # Defect 6: Prime-Power CRT, valley losses, address dead-zone & PAD masking
    clock_moduli: tuple[int, ...] = (4, 3)
    use_ortho_valley: bool = True
    reg_mask_pad: bool = True
    swap_reg_weight: float = 1.0
    addr_deadzone: float = 0.20
    addr_hard_snap: bool = False
    use_addr_valley: bool = True

    # Defect 7: Decoupled clock channel, attn3 pos encoding, probes & scan mode
    decoupled_clock_channel: bool = True
    clock_state_mode: str = "dedicated_crt_dials"
    pos_encoding: str = "rope"
    rope_base: float = 10000.0
    rope_scale: float = 1.0
    attn_window: int | None = None
    use_abs_pos_emb: bool = False
    max_pos_emb: int = 512
    enable_probes: bool = True
    probe_loss_balancing: str = "per_op_token"
    use_chunk_parallel_scan: bool = True
    scan_chunk_size: int = 16

    # Opt-in v1.2.1 breakthrough controls (defaults preserve exact exp10 behavior)
    hb_init_bias: float | None = None
    hb_deadzone: float = 0.0
    clk_beta_init_bias: float | None = None
    clk_th_init_std: float = 0.05
    clk_out_mlp: bool = False
    emb_init_std: float | None = None
    clk_beta_sparsity_weight: float = 0.0
    aux_lin2_probe_weight: float = 0.0
    std_alpha_max: float | None = None
    wreath_gate_scale: float = 1.0
    clk_th_l2_weight: float = 0.0
    clk_beta_gate_scale: float = 1.0
    swap_beta_sparsity_weight: float = 0.0
    n_wreath_swap_heads: int | None = None
    layer_swap_heads: tuple[int | None, ...] | None = None
    use_snap_pull: bool = False
    clk_use_conv_in_gates: bool | None = None
    clk_beta_deadzone: float | None = None
    clk_th_deadzone: float = 0.0
    clk_use_snap_pull: bool | None = None
    swap_use_snap_pull: bool | None = None
    clk_beta_bimodal_l1_ratio: float = 0.0
    aux_lin1_clk_probe_weight: float = 0.0
    aux_lin2_swap_only_probe: bool = False
    layer_wreath_heads: tuple[int | None, ...] | None = None
    swap_nonneg_weight: float = 0.0
    swap_snap_pull_weight: float = 0.0
    clk_discrete_basis: bool = False
    clk_discrete_temp: float = 1.0
    clk_entropy_weight: float = 0.0
    clk_prob_snap_pull_weight: float = 0.0
    clk_k0_prior_weight: float = 0.0
    clk_beta_beyond_first_weight: float = 0.0
    clk_beta_sum_sparsity_weight: float = 0.0
    clk_gear_mode: str = "crt_dials"
    clk_gear_dim: int = 8
    clk_gear_reflections: int = 6
    clk_ortho_weight: float = 0.0
    clk_c_out_silu: bool = False
    clk_hh_b_init_bias: float = -1.0
    clk_o12_weight: float = 0.0
    clk_anti_trap_weight: float = 0.0
    clk_beta_max1_weight: float = 0.0

    def __init__(self, wreath_mode: str = "reflection_crt", **kwargs: Any) -> None:
        if wreath_mode not in ("reflection_crt", "exp9d_baseline", "deltanet", "custom"):
            raise ValueError(f"Unknown wreath_mode: {wreath_mode!r}")

        preset_key = "reflection_crt" if wreath_mode == "custom" else wreath_mode
        preset = dict(_MODE_PRESETS[preset_key])

        # Normalize accepted aliases before validation
        if "d_swap" in kwargs:
            d_swap_val = kwargs.pop("d_swap")
            kwargs.setdefault("d_rot", d_swap_val)
        if "use_2reflections" in kwargs:
            u2r = bool(kwargs.pop("use_2reflections"))
            kwargs.setdefault("n_reflections", 2 if u2r else 1)
        if "uncap_householder_hb" in kwargs:
            uncap = bool(kwargs.pop("uncap_householder_hb"))
            kwargs.setdefault("bound_hb_by_gate", not uncap)
        if "clock_angle_scale" in kwargs:
            kwargs.setdefault("max_clk_angle", kwargs.pop("clock_angle_scale"))
        if "uncap_clock_gate" in kwargs:
            uncap_c = bool(kwargs.pop("uncap_clock_gate"))
            kwargs.setdefault("bound_clk_by_gate", not uncap_c)
        if "include_ortho_valley" in kwargs:
            kwargs.setdefault("use_ortho_valley", bool(kwargs.pop("include_ortho_valley")))
        if "mask_pad_in_reg" in kwargs:
            kwargs.setdefault("reg_mask_pad", bool(kwargs.pop("mask_pad_in_reg")))
        if "decouple_swap_clock" in kwargs:
            kwargs.setdefault("decoupled_clock_channel", bool(kwargs.pop("decouple_swap_clock")))
        if "decouple_clock_swap_memory" in kwargs:
            kwargs.setdefault(
                "decoupled_clock_channel", bool(kwargs.pop("decouple_clock_swap_memory"))
            )

        valid_names = {f.name for f in fields(self)}
        unknown = set(kwargs) - valid_names
        if unknown:
            raise TypeError(f"WreathConfig() got unexpected keyword argument(s): {sorted(unknown)}")

        # Set dataclass field defaults first, overlay preset, then explicit kwargs
        for f in fields(self):
            setattr(self, f.name, f.default)
        self.wreath_mode = wreath_mode
        for k, v in preset.items():
            setattr(self, k, v)
        for k, v in kwargs.items():
            setattr(self, k, v)

        self.__post_init__()

    def __post_init__(self) -> None:
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if not (0 <= self.n_wreath_heads <= self.n_heads):
            raise ValueError(
                f"n_wreath_heads ({self.n_wreath_heads}) must satisfy 0 <= n_wreath_heads <= n_heads ({self.n_heads})"
            )
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.precision not in ("fp32", "bf16", "fp8_sim"):
            raise ValueError(f"Invalid precision: {self.precision!r}")
        if self.n_reflections < 1:
            raise ValueError(f"n_reflections must be >= 1, got {self.n_reflections}")
        if self.d_rot <= 0:
            raise ValueError(f"d_rot must be > 0, got {self.d_rot}")
        d_head = self.d_model // self.n_heads
        if self.d_rot > d_head:
            raise ValueError(
                f"d_rot ({self.d_rot}) cannot exceed d_head ({d_head})"
            )
        self.clock_moduli = tuple(int(m) for m in self.clock_moduli)
        if len(self.clock_moduli) < 1 or any(m < 2 for m in self.clock_moduli):
            raise ValueError(
                f"clock_moduli must be non-empty with all moduli >= 2, got {self.clock_moduli}"
            )
        if self.attn_window is not None and self.attn_window < 1:
            raise ValueError(
                f"attn_window must be >= 1 or None, got {self.attn_window}"
            )
        if self.scan_chunk_size < 1:
            raise ValueError(
                f"scan_chunk_size must be >= 1, got {self.scan_chunk_size}"
            )
        self.snap_boundary_token_ids = tuple(int(t) for t in self.snap_boundary_token_ids)
        if self.wreath_layers is not None:
            self.wreath_layers = tuple(int(i) for i in self.wreath_layers)
            if any(not (0 <= idx < 3) for idx in self.wreath_layers):
                raise ValueError(
                    f"wreath_layers indices must be in (0, 1, 2), got {self.wreath_layers}"
                )
        if self.layer_swap_heads is not None:
            self.layer_swap_heads = tuple(
                None if v is None else int(v) for v in self.layer_swap_heads
            )
            if len(self.layer_swap_heads) != 3:
                raise ValueError(
                    f"layer_swap_heads must have length 3 (for lin0, lin1, lin2), got {self.layer_swap_heads}"
                )
        if self.layer_wreath_heads is not None:
            self.layer_wreath_heads = tuple(
                None if v is None else int(v) for v in self.layer_wreath_heads
            )
            if len(self.layer_wreath_heads) != 3:
                raise ValueError(
                    f"layer_wreath_heads must have length 3 (for lin0, lin1, lin2), got {self.layer_wreath_heads}"
                )
            for v in self.layer_wreath_heads:
                if v is not None and not (0 <= v <= self.n_heads):
                    raise ValueError(
                        f"layer_wreath_heads entries must satisfy 0 <= v <= n_heads ({self.n_heads}) or None, got {self.layer_wreath_heads}"
                    )
            if (not self.use_wreath or self.n_wreath_heads <= 0) and any(
                v is not None and v > 0 for v in self.layer_wreath_heads
            ):
                raise ValueError(
                    f"layer_wreath_heads has positive entries {self.layer_wreath_heads} while use_wreath={self.use_wreath}, n_wreath_heads={self.n_wreath_heads}"
                )
        if self.snap_mode not in ("token", "fixed_chunk", "op_boundary", "none"):
            raise ValueError(f"Unknown snap_mode: {self.snap_mode!r}")
        if self.clock_state_mode not in ("entangled_s", "split_norm_s", "dedicated_crt_dials"):
            raise ValueError(f"Unknown clock_state_mode: {self.clock_state_mode!r}")
        if self.alpha_deadzone_mode not in ("none", "upper", "symmetric"):
            raise ValueError(f"Unknown alpha_deadzone_mode: {self.alpha_deadzone_mode!r}")
        if self.pos_encoding not in ("rope", "nope", "alibi", "rope_scaled", "rope_sliding"):
            raise ValueError(f"Unknown pos_encoding: {self.pos_encoding!r}")
        if self.pos_encoding in ("rope", "rope_scaled", "rope_sliding") and d_head % 2 != 0:
            raise ValueError(
                f"d_head ({d_head} = d_model // n_heads) must be even for pos_encoding={self.pos_encoding!r}"
            )
        if self.probe_loss_balancing not in ("per_item", "per_op_token", "final_weighted"):
            raise ValueError(f"Unknown probe_loss_balancing: {self.probe_loss_balancing!r}")
        if not (0.0 <= self.hb_deadzone < 0.5):
            raise ValueError(f"hb_deadzone must satisfy 0.0 <= hb_deadzone < 0.5, got {self.hb_deadzone}")
        if self.clk_th_init_std <= 0.0:
            raise ValueError(f"clk_th_init_std must be > 0, got {self.clk_th_init_std}")
        if self.emb_init_std is not None and self.emb_init_std <= 0.0:
            raise ValueError(f"emb_init_std must be > 0 or None, got {self.emb_init_std}")
        if self.clk_beta_sparsity_weight < 0.0:
            raise ValueError(f"clk_beta_sparsity_weight must be >= 0, got {self.clk_beta_sparsity_weight}")
        if self.aux_lin2_probe_weight < 0.0:
            raise ValueError(f"aux_lin2_probe_weight must be >= 0, got {self.aux_lin2_probe_weight}")
        if self.std_alpha_max is not None and not (0.0 < self.std_alpha_max <= 1.0):
            raise ValueError(f"std_alpha_max must be in (0, 1] or None, got {self.std_alpha_max}")
        if self.wreath_gate_scale <= 0.0:
            raise ValueError(f"wreath_gate_scale must be > 0, got {self.wreath_gate_scale}")
        if self.clk_th_l2_weight < 0.0:
            raise ValueError(f"clk_th_l2_weight must be >= 0, got {self.clk_th_l2_weight}")
        if self.clk_beta_gate_scale <= 0.0:
            raise ValueError(f"clk_beta_gate_scale must be > 0, got {self.clk_beta_gate_scale}")
        if self.swap_beta_sparsity_weight < 0.0:
            raise ValueError(f"swap_beta_sparsity_weight must be >= 0, got {self.swap_beta_sparsity_weight}")
        if self.n_wreath_swap_heads is not None and not (0 <= self.n_wreath_swap_heads <= self.n_wreath_heads):
            raise ValueError(
                f"n_wreath_swap_heads ({self.n_wreath_swap_heads}) must satisfy 0 <= n_wreath_swap_heads <= n_wreath_heads ({self.n_wreath_heads})"
            )
        active_layers = self.resolved_wreath_layers
        eff_layer_wreath_heads = []
        for idx in range(3):
            if idx not in active_layers:
                eff_w = 0
            elif self.layer_wreath_heads is not None and self.layer_wreath_heads[idx] is not None:
                eff_w = int(self.layer_wreath_heads[idx])
            else:
                eff_w = int(self.n_wreath_heads)
            eff_layer_wreath_heads.append(eff_w)

        if self.layer_swap_heads is not None:
            for idx, swap_v in enumerate(self.layer_swap_heads):
                if swap_v is not None and not (0 <= swap_v <= eff_layer_wreath_heads[idx]):
                    raise ValueError(
                        f"layer_swap_heads[{idx}]={swap_v} must satisfy 0 <= swap_h <= eff_layer_wreath_heads[{idx}] ({eff_layer_wreath_heads[idx]})"
                    )
        elif self.n_wreath_swap_heads is not None:
            for idx, eff_w in enumerate(eff_layer_wreath_heads):
                if eff_w > 0 and not (0 <= self.n_wreath_swap_heads <= eff_w):
                    raise ValueError(
                        f"n_wreath_swap_heads={self.n_wreath_swap_heads} exceeds eff_layer_wreath_heads[{idx}]={eff_w}"
                    )

        if self.clk_beta_deadzone is not None and not (0.0 <= self.clk_beta_deadzone < 0.5):
            raise ValueError(
                f"clk_beta_deadzone must satisfy 0.0 <= clk_beta_deadzone < 0.5 or None, got {self.clk_beta_deadzone}"
            )
        if not (0.0 <= self.clk_th_deadzone < 0.5):
            raise ValueError(
                f"clk_th_deadzone must satisfy 0.0 <= clk_th_deadzone < 0.5, got {self.clk_th_deadzone}"
            )
        if self.clk_beta_bimodal_l1_ratio < 0.0:
            raise ValueError(
                f"clk_beta_bimodal_l1_ratio must be >= 0, got {self.clk_beta_bimodal_l1_ratio}"
            )
        if self.aux_lin1_clk_probe_weight < 0.0:
            raise ValueError(
                f"aux_lin1_clk_probe_weight must be >= 0, got {self.aux_lin1_clk_probe_weight}"
            )
        if self.clk_discrete_basis and (
            not self.decoupled_clock_channel or self.clock_state_mode != "dedicated_crt_dials"
        ):
            raise ValueError(
                "clk_discrete_basis=True requires decoupled_clock_channel=True and clock_state_mode='dedicated_crt_dials'"
            )
        if self.swap_nonneg_weight < 0.0:
            raise ValueError(f"swap_nonneg_weight must be >= 0, got {self.swap_nonneg_weight}")
        if self.swap_snap_pull_weight < 0.0:
            raise ValueError(f"swap_snap_pull_weight must be >= 0, got {self.swap_snap_pull_weight}")
        if self.clk_discrete_temp <= 0.0:
            raise ValueError(f"clk_discrete_temp must be > 0, got {self.clk_discrete_temp}")
        if self.clk_entropy_weight < 0.0:
            raise ValueError(f"clk_entropy_weight must be >= 0, got {self.clk_entropy_weight}")
        if self.clk_prob_snap_pull_weight < 0.0:
            raise ValueError(
                f"clk_prob_snap_pull_weight must be >= 0, got {self.clk_prob_snap_pull_weight}"
            )
        if self.clk_k0_prior_weight < 0.0:
            raise ValueError(f"clk_k0_prior_weight must be >= 0, got {self.clk_k0_prior_weight}")
        if self.clk_beta_beyond_first_weight < 0.0:
            raise ValueError(
                f"clk_beta_beyond_first_weight must be >= 0, got {self.clk_beta_beyond_first_weight}"
            )
        if self.clk_beta_sum_sparsity_weight < 0.0:
            raise ValueError(
                f"clk_beta_sum_sparsity_weight must be >= 0, got {self.clk_beta_sum_sparsity_weight}"
            )
        if self.clk_gear_mode not in {"crt_dials", "householder_gear"}:
            raise ValueError(
                f"clk_gear_mode must be 'crt_dials' or 'householder_gear', got {self.clk_gear_mode!r}"
            )
        if self.clk_gear_mode == "householder_gear" and (
            not self.decoupled_clock_channel or self.clock_state_mode != "dedicated_crt_dials"
        ):
            raise ValueError(
                "clk_gear_mode='householder_gear' requires decoupled_clock_channel=True and clock_state_mode='dedicated_crt_dials'"
            )
        if self.clk_gear_dim < 2:
            raise ValueError(f"clk_gear_dim must be >= 2, got {self.clk_gear_dim}")
        if self.clk_gear_reflections < 1:
            raise ValueError(
                f"clk_gear_reflections must be >= 1, got {self.clk_gear_reflections}"
            )
        if self.clk_gear_mode == "householder_gear":
            if self.clk_gear_dim % 2 != 0:
                raise ValueError(
                    f"clk_gear_dim must be even for clk_gear_mode='householder_gear', got {self.clk_gear_dim}"
                )
            if self.clk_gear_reflections < 2:
                raise ValueError(
                    f"clk_gear_reflections must be >= 2 for clk_gear_mode='householder_gear', got {self.clk_gear_reflections}"
                )
        if self.clk_ortho_weight < 0.0:
            raise ValueError(f"clk_ortho_weight must be >= 0, got {self.clk_ortho_weight}")
        if self.clk_o12_weight < 0.0:
            raise ValueError(f"clk_o12_weight must be >= 0, got {self.clk_o12_weight}")
        if self.clk_anti_trap_weight < 0.0:
            raise ValueError(
                f"clk_anti_trap_weight must be >= 0, got {self.clk_anti_trap_weight}"
            )
        if self.clk_beta_max1_weight < 0.0:
            raise ValueError(
                f"clk_beta_max1_weight must be >= 0, got {self.clk_beta_max1_weight}"
            )

    @property
    def d_swap(self) -> int:
        return self.d_rot

    @property
    def use_2reflections(self) -> bool:
        return self.n_reflections >= 2

    @property
    def resolved_wreath_layers(self) -> tuple[int, ...]:
        if not self.use_wreath or self.n_wreath_heads <= 0:
            return ()
        if self.wreath_layers is not None:
            return self.wreath_layers
        return (2,) if self.alternating_layers else (1, 2)

    @classmethod
    def exp9d_baseline(cls, **overrides: Any) -> "WreathConfig":
        return cls(wreath_mode="exp9d_baseline", **overrides)

    @classmethod
    def reflection_crt(cls, **overrides: Any) -> "WreathConfig":
        return cls(wreath_mode="reflection_crt", **overrides)

    @classmethod
    def deltanet(cls, **overrides: Any) -> "WreathConfig":
        return cls(wreath_mode="deltanet", **overrides)


# =====================================================================
# 3. Work-Efficient 2-Level & Segmented Scans (CPU & MPS Safe)
# =====================================================================
def _mat_mul_prec(a: torch.Tensor, b: torch.Tensor, precision: str, training: bool) -> torch.Tensor:
    if precision == "fp8_sim":
        return fp8_matmul(a, b, use_ste=training)
    return torch.matmul(a, b)


def _cast_scan_tensor(x: torch.Tensor, precision: str, training: bool) -> torch.Tensor:
    if precision == "fp32":
        return x.float()
    return cast_precision(x, precision, use_ste=training)


def _parallel_prefix_matmul(
    G: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Inclusive right-to-left prefix product U[..., t] = G[..., t] @ ... @ G[..., 0]."""
    T = G.shape[-3]
    U = _cast_scan_tensor(G, precision, training)
    step = 1
    while step < T:
        left = U[..., :-step, :, :]
        right = U[..., step:, :, :]
        merged = _mat_mul_prec(right, left, precision, training)
        if snap_fn is not None:
            merged = snap_fn(merged)
            if precision == "fp8_sim":
                merged = quantize_fp8_e4m3(merged, use_ste=training)
        U = torch.cat([U[..., :step, :, :], merged], dim=-3)
        step *= 2
    return U


def _thin_op_boundaries(boundary_mask: torch.Tensor, min_interval: int) -> torch.Tensor:
    """Keeps op boundaries spaced by at least `min_interval` tokens per batch row."""
    if min_interval <= 1:
        return boundary_mask
    B, T = boundary_mask.shape
    out = torch.zeros_like(boundary_mask)
    bm_cpu = boundary_mask.detach().cpu()
    for b in range(B):
        last = -min_interval
        idxs = torch.nonzero(bm_cpu[b], as_tuple=False).squeeze(-1).tolist()
        kept = []
        for idx in idxs:
            if idx - last >= min_interval:
                kept.append(idx)
                last = idx
        if kept:
            out[b, kept] = True
    return out


def chunk_parallel_group_scan(
    G: torch.Tensor,
    snap_chunk_size: int | None = None,
    snap_mode: str = "token",
    boundary_mask: torch.Tensor | None = None,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    precision: str = "fp32",
    training: bool = False,
    scan_chunk_size: int = 16,
) -> torch.Tensor:
    """2-level / segmented chunk-parallel group scan on `[B, M, T, d, d]`."""
    B, M, T, d, _ = G.shape
    if T == 0:
        return _cast_scan_tensor(G, precision, training)

    use_snap = (
        snap_fn is not None
        and snap_chunk_size is not None
        and snap_chunk_size > 0
        and snap_mode != "none"
    )

    # ---- Op-Boundary-Aware Segmented Scan ----
    if use_snap and snap_mode == "op_boundary" and boundary_mask is not None:
        thinned = _thin_op_boundaries(boundary_mask, int(snap_chunk_size))
        is_start = torch.zeros((B, T), dtype=torch.bool, device=G.device)
        is_start[:, 0] = True
        if T > 1:
            is_start[:, 1:] = thinned[:, :-1]
        seg_id = torch.cumsum(is_start.long(), dim=1) - 1  # [B, T]
        pos = torch.arange(T, device=G.device).unsqueeze(0).expand(B, T)
        seg_head = torch.cummax(
            torch.where(is_start, pos, torch.full_like(pos, -1)), dim=1
        ).values
        max_seg = int((pos - seg_head).max().item()) + 1

        P = _cast_scan_tensor(G, precision, training)
        st = 1
        while st < max_seg and st < T:
            same_seg = seg_id[:, st:] == seg_id[:, :-st]
            merged = _mat_mul_prec(P[:, :, st:], P[:, :, :-st], precision, training)
            P_tail = torch.where(
                same_seg.view(B, 1, T - st, 1, 1), merged, P[:, :, st:]
            )
            P = torch.cat([P[:, :, :st], P_tail], dim=2)
            st *= 2

        b_idx, t_idx = torch.nonzero(thinned, as_tuple=True)
        if b_idx.numel() == 0:
            return P

        K_max = int(seg_id[:, -1].max().item()) + 1
        eye_d = torch.eye(d, device=G.device, dtype=P.dtype)
        seg_mats = eye_d.view(1, 1, 1, d, d).expand(B, M, K_max, d, d).clone()

        s_idx = seg_id[b_idx, t_idx]
        ends = P[b_idx, :, t_idx]  # [N_b, M, d, d]
        snapped_ends = snap_fn(ends.reshape(-1, d, d)).reshape(-1, M, d, d)
        if precision == "fp8_sim":
            snapped_ends = quantize_fp8_e4m3(snapped_ends, use_ste=training)
        seg_mats[b_idx, :, s_idx] = snapped_ends

        U_inter = _parallel_prefix_matmul(
            seg_mats, precision=precision, training=training, snap_fn=snap_fn
        )
        eye_init = eye_d.view(1, 1, 1, d, d).expand(B, M, 1, d, d)
        prev_seg = torch.cat([eye_init, U_inter[:, :, :-1]], dim=2)
        prev_tok = prev_seg.gather(
            dim=2, index=seg_id.view(B, 1, T, 1, 1).expand(B, M, T, d, d)
        )
        U_full = _mat_mul_prec(P, prev_tok, precision, training)
        U_full[b_idx, :, t_idx] = U_inter[b_idx, :, s_idx]
        return U_full

    # ---- Token-Aligned Snapping or Unsnapped 2-Level Chunk Scan ----
    chunk_c = int(snap_chunk_size) if use_snap else max(1, int(scan_chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    G_cast = _cast_scan_tensor(G, precision, training)
    eye_d = torch.eye(d, device=G.device, dtype=G_cast.dtype)
    if pad > 0:
        eye_pad = eye_d.view(1, 1, 1, d, d).expand(B, M, pad, d, d)
        Gp = torch.cat([G_cast, eye_pad], dim=2)
    else:
        Gp = G_cast

    nc = Gp.shape[2] // chunk_c
    Gc = Gp.view(B, M, nc, chunk_c, d, d)
    U_intra = _parallel_prefix_matmul(
        Gc, precision=precision, training=training, snap_fn=None
    )

    if nc > 1 or use_snap:
        totals = U_intra[:, :, :, -1]
        if use_snap:
            totals = snap_fn(totals.reshape(-1, d, d)).view(B, M, nc, d, d)
            if precision == "fp8_sim":
                totals = quantize_fp8_e4m3(totals, use_ste=training)
        U_inter = _parallel_prefix_matmul(
            totals,
            precision=precision,
            training=training,
            snap_fn=snap_fn if use_snap else None,
        )
        eye_init = eye_d.view(1, 1, 1, d, d).expand(B, M, 1, d, d)
        prev = torch.cat([eye_init, U_inter[:, :, :-1]], dim=2)
        U_full = _mat_mul_prec(U_intra, prev.unsqueeze(3), precision, training)
        if use_snap:
            # Boundary parity fix: exact snapped value at chunk-end positions
            U_full = torch.cat([U_full[:, :, :, :-1], U_inter.unsqueeze(3)], dim=3)
    else:
        U_full = U_intra

    return U_full.reshape(B, M, -1, d, d)[:, :, :T]


def sequential_group_scan(
    G: torch.Tensor,
    snap_chunk_size: int | None = None,
    snap_mode: str = "token",
    boundary_mask: torch.Tensor | None = None,
    snap_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    precision: str = "fp32",
    training: bool = False,
) -> torch.Tensor:
    """Reference sequential group scan on `[B, M, T, d, d]`."""
    B, M, T, d, _ = G.shape
    G_cast = _cast_scan_tensor(G, precision, training)
    U = torch.eye(d, device=G.device, dtype=G_cast.dtype).view(1, 1, d, d).expand(B, M, d, d).clone()
    use_snap = (
        snap_fn is not None
        and snap_chunk_size is not None
        and snap_chunk_size > 0
        and snap_mode != "none"
    )
    thinned = (
        _thin_op_boundaries(boundary_mask, int(snap_chunk_size))
        if (use_snap and snap_mode == "op_boundary" and boundary_mask is not None)
        else None
    )
    outs = []
    for t in range(T):
        U = _mat_mul_prec(G_cast[:, :, t], U, precision, training)
        if use_snap:
            if thinned is not None:
                bm_t = thinned[:, t]
                if bm_t.any():
                    snapped = snap_fn(U[bm_t].reshape(-1, d, d)).reshape(-1, M, d, d)
                    if precision == "fp8_sim":
                        snapped = quantize_fp8_e4m3(snapped, use_ste=training)
                    U = U.clone()
                    U[bm_t] = snapped
            elif (t + 1) % int(snap_chunk_size) == 0:
                U = snap_fn(U.reshape(-1, d, d)).view(B, M, d, d)
                if precision == "fp8_sim":
                    U = quantize_fp8_e4m3(U, use_ste=training)
        outs.append(U)
    return torch.stack(outs, dim=2)


def chunk_parallel_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    chunk_size: int = 16,
) -> torch.Tensor:
    """2-level chunk-parallel Gated DeltaNet scan.

    Inputs:
      k: `[B, T, H, d_k]`, v: `[B, T, H, d_v]`, q: `[B, T, H, d_k]`,
      alpha: `[B, T, H]`, beta: `[B, T, H]`.
    Returns `[B, T, H, d_v]`.
    """
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    if T == 0:
        return v.new_zeros((B, 0, H, d_v))

    chunk_c = max(1, int(chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    if pad > 0:
        k_p = F.pad(k, (0, 0, 0, 0, 0, pad))
        v_p = F.pad(v, (0, 0, 0, 0, 0, pad))
        alpha_p = F.pad(alpha, (0, 0, 0, pad), value=1.0)  # A_pad = I!
        beta_p = F.pad(beta, (0, 0, 0, pad), value=0.0)    # B_pad = 0!
    else:
        k_p, v_p, alpha_p, beta_p = k, v, alpha, beta

    Tp = k_p.shape[1]
    nc = Tp // chunk_c

    # Transpose to [B, H, nc, C, ...]
    kc = _cast_scan_tensor(k_p.permute(0, 2, 1, 3), precision, training).view(
        B, H, nc, chunk_c, d_k
    )
    vc = _cast_scan_tensor(v_p.permute(0, 2, 1, 3), precision, training).view(
        B, H, nc, chunk_c, d_v
    )
    ac = _cast_scan_tensor(alpha_p.permute(0, 2, 1), precision, training).view(
        B, H, nc, chunk_c, 1, 1
    )
    bc = _cast_scan_tensor(beta_p.permute(0, 2, 1), precision, training).view(
        B, H, nc, chunk_c
    )

    I_k = torch.eye(d_k, device=k.device, dtype=kc.dtype).view(1, 1, 1, 1, d_k, d_k)
    kk = kc.unsqueeze(-1) * kc.unsqueeze(-2)
    A = ac * (I_k - bc.unsqueeze(-1).unsqueeze(-1) * kk)
    B_op = (vc * bc.unsqueeze(-1)).unsqueeze(-1) * kc.unsqueeze(-2)
    if precision == "fp8_sim":
        A = quantize_fp8_e4m3(A, use_ste=training)
        B_op = quantize_fp8_e4m3(B_op, use_ste=training)

    st = 1
    while st < chunk_c:
        Al, Bl = A[:, :, :, :-st], B_op[:, :, :, :-st]
        Ar, Br = A[:, :, :, st:], B_op[:, :, :, st:]
        Am = _mat_mul_prec(Al, Ar, precision, training)
        Bm = _mat_mul_prec(Bl, Ar, precision, training) + Br
        if precision == "fp8_sim":
            Bm = quantize_fp8_e4m3(Bm, use_ste=training)
        A = torch.cat([A[:, :, :, :st], Am], dim=3)
        B_op = torch.cat([B_op[:, :, :, :st], Bm], dim=3)
        st *= 2

    if nc > 1:
        Ac, Bc = A[:, :, :, -1], B_op[:, :, :, -1]  # [B, H, nc, ...]
        st = 1
        while st < nc:
            Al, Bl = Ac[:, :, :-st], Bc[:, :, :-st]
            Ar, Br = Ac[:, :, st:], Bc[:, :, st:]
            Am = _mat_mul_prec(Al, Ar, precision, training)
            Bm = _mat_mul_prec(Bl, Ar, precision, training) + Br
            if precision == "fp8_sim":
                Bm = quantize_fp8_e4m3(Bm, use_ste=training)
            Ac = torch.cat([Ac[:, :, :st], Am], dim=2)
            Bc = torch.cat([Bc[:, :, :st], Bm], dim=2)
            st *= 2

        z0 = torch.zeros((B, H, 1, d_v, d_k), device=k.device, dtype=kc.dtype)
        S_prev = torch.cat([z0, Bc[:, :, :-1]], dim=2)
        S_full = _mat_mul_prec(S_prev.unsqueeze(3), A, precision, training) + B_op
        if precision == "fp8_sim":
            S_full = quantize_fp8_e4m3(S_full, use_ste=training)
    else:
        S_full = B_op

    S_all = S_full.reshape(B, H, Tp, d_v, d_k)[:, :, :T].permute(0, 2, 1, 3, 4)
    q_c = _cast_scan_tensor(q, precision, training)
    if precision == "fp8_sim":
        out = fp8_matmul(S_all, q_c.unsqueeze(-1), use_ste=training).squeeze(-1)
    else:
        out = torch.matmul(S_all, q_c.unsqueeze(-1)).squeeze(-1)
    return out.to(v.dtype)


def sequential_delta_scan(
    k: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
) -> torch.Tensor:
    """Reference sequential Gated DeltaNet scan matching exp9:276–290."""
    B, T, H, d_k = k.shape
    d_v = v.shape[-1]
    kc = _cast_scan_tensor(k, precision, training)
    vc = _cast_scan_tensor(v, precision, training)
    qc = _cast_scan_tensor(q, precision, training)
    ac = _cast_scan_tensor(alpha, precision, training)
    bc = _cast_scan_tensor(beta, precision, training)

    S = torch.zeros((B, H, d_v, d_k), device=k.device, dtype=kc.dtype)
    outs = []
    for t in range(T):
        kt = kc[:, t]
        vt = vc[:, t]
        qt = qc[:, t]
        at = ac[:, t].view(B, H, 1, 1)
        bt = bc[:, t].view(B, H, 1)
        S = at * S
        if precision == "fp8_sim":
            S = quantize_fp8_e4m3(S, use_ste=training)
            pred_v = fp8_matmul(S, kt.unsqueeze(-1), use_ste=training).squeeze(-1)
            delta = quantize_fp8_e4m3((vt - pred_v) * bt, use_ste=training)
            S = quantize_fp8_e4m3(
                S + quantize_fp8_e4m3(delta.unsqueeze(-1) * kt.unsqueeze(-2), use_ste=training),
                use_ste=training,
            )
            outs.append(fp8_matmul(S, qt.unsqueeze(-1), use_ste=training).squeeze(-1))
        else:
            pred_v = torch.einsum("bhvk,bhk->bhv", S, kt)
            delta = (vt - pred_v) * bt
            S = S + torch.einsum("bhv,bhk->bhvk", delta, kt)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, qt))
    return torch.stack(outs, dim=1).to(v.dtype)


def chunk_parallel_scalar_affine_scan(
    c_beta: torch.Tensor,
    w_hand: torch.Tensor,
    init_state: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
    chunk_size: int = 16,
) -> torch.Tensor:
    """2-level chunk-parallel scan for `S_t = (1 - c_beta_t) S_{t-1} + c_beta_t w_hand_t`.

    `c_beta`: `[B, T, M]`, `w_hand`: `[B, T, M, 2]`, `init_state`: `[B, M, 2]`.
    Returns `[B, T, M, 2]`.
    """
    B, T, M = c_beta.shape
    if T == 0:
        return w_hand
    chunk_c = max(1, int(chunk_size))
    pad = (chunk_c - (T % chunk_c)) % chunk_c
    cb_p = F.pad(c_beta, (0, 0, 0, pad), value=0.0) if pad > 0 else c_beta
    wh_p = F.pad(w_hand, (0, 0, 0, 0, 0, pad), value=0.0) if pad > 0 else w_hand

    Tp = cb_p.shape[1]
    nc = Tp // chunk_c
    a = _cast_scan_tensor((1.0 - cb_p).unsqueeze(-1), precision, training).view(
        B, nc, chunk_c, M, 1
    )
    b = _cast_scan_tensor(cb_p.unsqueeze(-1) * wh_p, precision, training).view(
        B, nc, chunk_c, M, 2
    )

    st = 1
    while st < chunk_c:
        al, bl = a[:, :, :-st], b[:, :, :-st]
        ar, br = a[:, :, st:], b[:, :, st:]
        am = ar * al
        bm = ar * bl + br
        if precision == "fp8_sim":
            am = quantize_fp8_e4m3(am, use_ste=training)
            bm = quantize_fp8_e4m3(bm, use_ste=training)
        a = torch.cat([a[:, :, :st], am], dim=2)
        b = torch.cat([b[:, :, :st], bm], dim=2)
        st *= 2

    if nc > 1:
        ac, bc = a[:, :, -1], b[:, :, -1]
        st = 1
        while st < nc:
            al, bl = ac[:, :-st], bc[:, :-st]
            ar, br = ac[:, st:], bc[:, st:]
            am = ar * al
            bm = ar * bl + br
            if precision == "fp8_sim":
                am = quantize_fp8_e4m3(am, use_ste=training)
                bm = quantize_fp8_e4m3(bm, use_ste=training)
            ac = torch.cat([ac[:, :st], am], dim=1)
            bc = torch.cat([bc[:, :st], bm], dim=1)
            st *= 2

        init_c = _cast_scan_tensor(init_state, precision, training).unsqueeze(1)
        chunk_ends = ac[:, :-1] * init_c + bc[:, :-1]
        prev = torch.cat([init_c, chunk_ends], dim=1)
        s_full = a * prev.unsqueeze(2) + b
    else:
        init_c = _cast_scan_tensor(init_state, precision, training).view(B, 1, 1, M, 2)
        s_full = a * init_c + b

    if precision == "fp8_sim":
        s_full = quantize_fp8_e4m3(s_full, use_ste=training)
    return s_full.reshape(B, Tp, M, 2)[:, :T]


def sequential_scalar_affine_scan(
    c_beta: torch.Tensor,
    w_hand: torch.Tensor,
    init_state: torch.Tensor,
    precision: str = "fp32",
    training: bool = False,
) -> torch.Tensor:
    """Reference sequential scalar affine scan matching `chunk_parallel_scalar_affine_scan`."""
    B, T, M = c_beta.shape
    cb = _cast_scan_tensor(c_beta, precision, training)
    wh = _cast_scan_tensor(w_hand, precision, training)
    S = _cast_scan_tensor(init_state, precision, training).clone()
    outs = []
    for t in range(T):
        bt = cb[:, t].unsqueeze(-1)
        S = (1.0 - bt) * S + bt * wh[:, t]
        if precision == "fp8_sim":
            S = quantize_fp8_e4m3(S, use_ste=training)
        outs.append(S)
    return torch.stack(outs, dim=1)


# =====================================================================
# 4. WreathLinearLayer
# =====================================================================
class WreathLinearLayer(nn.Module):
    """Multi-head Gated DeltaNet layer with configurable Dual-Gear Wreath tracking."""

    def __init__(self, config: WreathConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        base_w = (
            config.n_wreath_heads if layer_idx in config.resolved_wreath_layers else 0
        )
        if (
            config.layer_wreath_heads is not None
            and layer_idx < len(config.layer_wreath_heads)
            and config.layer_wreath_heads[layer_idx] is not None
        ):
            self.n_wreath_heads = (
                int(config.layer_wreath_heads[layer_idx])
                if layer_idx in config.resolved_wreath_layers
                else 0
            )
        else:
            self.n_wreath_heads = base_w

        swap_heads_cfg = (
            config.layer_swap_heads[layer_idx]
            if (config.layer_swap_heads is not None and layer_idx < len(config.layer_swap_heads))
            else config.n_wreath_swap_heads
        )
        self._swap_heads_cfg = swap_heads_cfg
        self._S_w = (
            self.n_wreath_heads
            if swap_heads_cfg is None
            else min(self.n_wreath_heads, int(swap_heads_cfg))
        )
        self._C_w = max(0, self.n_wreath_heads - self._S_w)
        self.use_householder_clk_gear = bool(
            config.clk_gear_mode == "householder_gear"
            and self.n_wreath_heads > 0
            and config.clock_state_mode == "dedicated_crt_dials"
            and config.decoupled_clock_channel
            and self._S_w == 0
            and self._C_w > 0
        )

        # Base DeltaNet parameters (exact exp9d naming preserved)
        self.norm1 = nn.RMSNorm(self.d_model)
        if (not self.use_householder_clk_gear) or (self.n_heads > self.n_wreath_heads):
            self.conv = nn.Conv1d(
                self.d_model, self.d_model, kernel_size=4, padding=3, groups=self.d_model
            )
            self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
            self.alpha_proj = nn.Linear(self.d_model, self.n_heads)
            self.beta_proj = nn.Linear(self.d_model, self.n_heads)
            nn.init.constant_(self.alpha_proj.bias, config.alpha_init_bias)
            nn.init.constant_(self.beta_proj.bias, config.beta_init_bias)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        if self.use_householder_clk_gear:
            d_g = int(config.clk_gear_dim)
            n_h = int(config.clk_gear_reflections)
            c_v_dim = 24
            self.clk_gear_dim = d_g
            self.clk_gear_reflections = n_h
            self.clk_gear_v_dim = c_v_dim
            self.c_hh_k = nn.Linear(self.d_model, n_h * d_g, bias=False)
            self.c_hh_b = nn.Linear(self.d_model, n_h)
            nn.init.constant_(self.c_hh_b.bias, float(config.clk_hh_b_init_bias))
            self.c_k = nn.Linear(self.d_model, d_g)
            self.c_v = nn.Linear(self.d_model, c_v_dim)
            self.c_beta = nn.Linear(self.d_model, 1)
            cbeta_init = (
                float(config.clk_beta_init_bias)
                if config.clk_beta_init_bias is not None
                else -2.0
            )
            nn.init.constant_(self.c_beta.bias, cbeta_init)
            self.c_probes = nn.Parameter(torch.eye(d_g))
            if config.clk_c_out_silu:
                self.c_out = nn.Sequential(
                    nn.LayerNorm(d_g * c_v_dim),
                    nn.Linear(d_g * c_v_dim, 128),
                    nn.SiLU(),
                    nn.Linear(128, self.d_model, bias=False),
                )
            else:
                self.c_out = nn.Sequential(
                    nn.LayerNorm(d_g * c_v_dim),
                    nn.Linear(d_g * c_v_dim, self.d_model, bias=False),
                )
        elif self.n_wreath_heads > 0:
            self.d_rot = config.d_rot
            self.n_reflections = config.n_reflections
            self.n_dials = len(config.clock_moduli)

            self.w_hh_k = nn.Linear(
                self.d_model,
                self.n_wreath_heads * self.n_reflections * self.d_rot,
                bias=False,
            )
            self.w_hh_b = nn.Linear(
                self.d_model, self.n_wreath_heads * self.n_reflections
            )
            if config.clk_discrete_basis:
                self.w_clk_logits = nn.Linear(
                    self.d_model, self.n_wreath_heads * sum(config.clock_moduli)
                )
                nn.init.normal_(self.w_clk_logits.weight, std=float(config.clk_th_init_std))
                nn.init.zeros_(self.w_clk_logits.bias)
            else:
                self.w_clk_th = nn.Linear(
                    self.d_model, self.n_wreath_heads * self.n_dials
                )
                nn.init.normal_(self.w_clk_th.weight, std=float(config.clk_th_init_std))
                nn.init.zeros_(self.w_clk_th.bias)
            hb_bias = (
                float(config.hb_init_bias)
                if config.hb_init_bias is not None
                else (0.0 if config.active_gate_init else -1.5)
            )
            nn.init.constant_(self.w_hh_b.bias, hb_bias)

            swap_init = 0.0 if config.active_gate_init else -3.5
            clk_init = 0.6 if config.active_gate_init else 0.0
            self.wreath_swap_gate = nn.Parameter(
                torch.full((self.n_wreath_heads,), swap_init)
            )
            self.wreath_clk_gate = nn.Parameter(
                torch.full((self.n_wreath_heads,), clk_init)
            )

            if (
                config.decoupled_clock_channel
                and config.clock_state_mode == "dedicated_crt_dials"
            ):
                self.w_clk_phi = nn.Linear(
                    self.d_model, self.n_wreath_heads * self.n_dials
                )
                self.w_clk_beta = nn.Linear(
                    self.d_model, self.n_wreath_heads * self.n_dials
                )
                clk_beta_bias = (
                    float(config.clk_beta_init_bias)
                    if config.clk_beta_init_bias is not None
                    else float(config.beta_init_bias)
                )
                nn.init.constant_(self.w_clk_beta.bias, clk_beta_bias)
                if config.clk_out_mlp:
                    hid_clk = max(32, 2 * self.d_head)
                    self.clk_out_proj = nn.Sequential(
                        nn.LayerNorm(2 * self.n_dials),
                        nn.Linear(2 * self.n_dials, hid_clk),
                        nn.SiLU(),
                        nn.Linear(hid_clk, self.d_head, bias=False),
                    )
                else:
                    self.clk_out_proj = nn.Linear(
                        2 * self.n_dials, self.d_head, bias=False
                    )

        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = SwiGLU(self.d_model, mult=config.mlp_mult)

        self.last_reg_clk = torch.tensor(0.0)
        self.last_reg_swap = torch.tensor(0.0)
        self.last_reg_cbeta = torch.tensor(0.0)
        self.last_swap_neg_mean = torch.tensor(0.0)
        self.last_clk_ent = torch.tensor(0.0)
        self.last_clk_prob_err = torch.tensor(0.0)
        self.last_clk_ortho = torch.tensor(0.0)
        self.last_clk_o12 = torch.tensor(0.0)

    def _compute_swap_matrices(
        self,
        h_in: torch.Tensor,
        pad_mask: torch.Tensor | None,
        hb_deadzone_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Constructs per-token Householder group matrices `G` and swap valley loss."""
        B, T, _ = h_in.shape
        W = self.n_wreath_heads
        cfg = self.config
        R = self.n_reflections
        d_s = self.d_rot
        hb_dz = float(cfg.hb_deadzone if hb_deadzone_override is None else hb_deadzone_override)

        raw_k = self.w_hh_k(h_in).view(B, T, W, R, d_s)
        raw_b = self.w_hh_b(h_in).view(B, T, W, R)
        hk = F.normalize(raw_k, dim=-1)
        if hb_dz > 0.0:
            hb = 2.0 * apply_deadzone_gate(raw_b, zone=hb_dz, active=True)
        else:
            hb = 2.0 * torch.sigmoid(raw_b)
        if cfg.bound_hb_by_gate:
            g_swap = torch.sigmoid(self.wreath_swap_gate).view(1, 1, W, 1)
            hb = hb * g_swap

        if pad_mask is not None:
            hb = hb * pad_mask.to(hb.dtype).view(B, T, 1, 1)

        eye_s = torch.eye(d_s, device=h_in.device, dtype=h_in.dtype).view(
            1, 1, 1, d_s, d_s
        )
        G = eye_s.expand(B, T, W, d_s, d_s)
        for r in range(R):
            hk_r = hk[..., r, :]
            hb_r = hb[..., r].unsqueeze(-1).unsqueeze(-1)
            H_r = eye_s - hb_r * (hk_r.unsqueeze(-1) * hk_r.unsqueeze(-2))
            G = H_r if r == 0 else torch.matmul(H_r, G)

        pm1_tok = (d_s - (G ** 4).sum(dim=(-2, -1))) / float(d_s)  # [B, T, W]
        if cfg.use_ortho_valley:
            ortho_tok = (((G ** 2).sum(dim=-1) - 1.0) ** 2).mean(dim=-1)
            swap_tok = ortho_tok + pm1_tok
        else:
            swap_tok = pm1_tok

        if pad_mask is not None:
            m_f = pad_mask.to(swap_tok.dtype).unsqueeze(-1)
            denom = m_f.sum().clamp(min=1.0) * float(W)
            reg_swap = (swap_tok * m_f).sum() / denom
        else:
            reg_swap = swap_tok.mean()

        return G, reg_swap

    def _compute_clock_angles(
        self,
        h_in: torch.Tensor,
        pad_mask: torch.Tensor | None,
        clk_th_deadzone_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes per-dial clock rotation angles `th` and clock valley loss."""
        B, T, _ = h_in.shape
        W = self.n_wreath_heads
        cfg = self.config
        D_dials = self.n_dials
        th_dz = float(
            cfg.clk_th_deadzone if clk_th_deadzone_override is None else clk_th_deadzone_override
        )

        h_th = h_in * float(cfg.wreath_gate_scale) if cfg.wreath_gate_scale != 1.0 else h_in
        th = cfg.max_clk_angle * torch.tanh(self.w_clk_th(h_th)).view(
            B, T, W, D_dials
        )
        if th_dz > 0.0:
            th_hard = torch.where(th.abs() < th_dz, torch.zeros_like(th), th)
            th = th + (th_hard - th).detach()
        if cfg.bound_clk_by_gate:
            g_clk = torch.tanh(self.wreath_clk_gate).view(1, 1, W, 1)
            th = th * g_clk

        if pad_mask is not None:
            th = th * pad_mask.to(th.dtype).view(B, T, 1, 1)

        M_vec = torch.tensor(
            cfg.clock_moduli, device=h_in.device, dtype=th.dtype
        ).view(1, 1, 1, D_dials)
        clk_tok = 0.5 * (1.0 - torch.cos(M_vec * th))  # [B, T, W, D_dials]

        if pad_mask is not None:
            m_f = pad_mask.to(clk_tok.dtype).view(B, T, 1, 1)
            denom = m_f.sum().clamp(min=1.0) * float(W * D_dials)
            reg_clk = (clk_tok * m_f).sum() / denom
        else:
            reg_clk = clk_tok.mean()

        return th, reg_clk

    def _accumulate_phi(
        self,
        th: torch.Tensor,
        snap_c: int | None,
        boundary_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Cumulative clock angle `[B, T, W, D_dials]` with token or op-boundary snapping."""
        B, T, W, D_dials = th.shape
        cfg = self.config
        M_vec = torch.tensor(
            cfg.clock_moduli, device=th.device, dtype=th.dtype
        ).view(1, 1, 1, D_dials)
        step = (2.0 * math.pi) / M_vec

        use_snap = snap_c is not None and snap_c > 0 and cfg.snap_mode != "none"
        if not use_snap:
            return torch.cumsum(th, dim=1)

        if cfg.snap_mode == "op_boundary" and boundary_mask is not None:
            thinned = _thin_op_boundaries(boundary_mask, int(snap_c))
            is_start = torch.zeros((B, T), dtype=torch.bool, device=th.device)
            is_start[:, 0] = True
            if T > 1:
                is_start[:, 1:] = thinned[:, :-1]
            seg_id = torch.cumsum(is_start.long(), dim=1) - 1  # [B, T]
            global_cs = torch.cumsum(th, dim=1)
            # Offset at segment start = global_cs at (start_idx - 1), or 0 for seg 0
            start_b, start_t = torch.nonzero(is_start, as_tuple=True)
            K_max = int(seg_id[:, -1].max().item()) + 1
            offsets = th.new_zeros((B, K_max, W, D_dials))
            has_prev = start_t > 0
            if has_prev.any():
                sb = start_b[has_prev]
                st_p = start_t[has_prev]
                offsets[sb, seg_id[sb, st_p]] = global_cs[sb, st_p - 1]
            tok_off = offsets.gather(
                1, seg_id.view(B, T, 1, 1).expand(B, T, W, D_dials)
            )
            intra_cs = global_cs - tok_off

            b_idx, t_idx = torch.nonzero(thinned, as_tuple=True)
            if b_idx.numel() == 0:
                return global_cs
            s_idx = seg_id[b_idx, t_idx]
            seg_totals = th.new_zeros((B, K_max, W, D_dials))
            snapped_seg = torch.round(intra_cs[b_idx, t_idx] / step.view(1, 1, D_dials)) * step.view(1, 1, D_dials)
            seg_totals[b_idx, s_idx] = snapped_seg
            inter = torch.cumsum(seg_totals, dim=1)
            prev_seg = torch.cat([th.new_zeros((B, 1, W, D_dials)), inter[:, :-1]], dim=1)
            prev_tok = prev_seg.gather(
                1, seg_id.view(B, T, 1, 1).expand(B, T, W, D_dials)
            )
            phi = intra_cs + prev_tok
            phi[b_idx, t_idx] = inter[b_idx, s_idx]
            return phi

        # Token-aligned chunk snap (exact exp9:194–202 parity when D_dials == 1)
        pad = (int(snap_c) - (T % int(snap_c))) % int(snap_c)
        th_p = F.pad(th, (0, 0, 0, 0, 0, pad)) if pad else th
        nc = th_p.shape[1] // int(snap_c)
        intra = torch.cumsum(th_p.view(B, nc, int(snap_c), W, D_dials), dim=2)
        step_w = step.view(1, 1, 1, D_dials)
        totals = torch.round(intra[:, :, -1] / step_w) * step_w
        inter = torch.cumsum(totals, dim=1)
        prev = torch.cat([th.new_zeros((B, 1, W, D_dials)), inter[:, :-1]], dim=1)
        phi_full = intra + prev.unsqueeze(2)
        phi_full = torch.cat([phi_full[:, :, :-1], inter.unsqueeze(2)], dim=2)
        return phi_full.reshape(B, -1, W, D_dials)[:, :T]

    def _run_swap_scan(
        self,
        G: torch.Tensor,
        snap_c: int | None,
        boundary_mask: torch.Tensor | None,
        precision_override: str | None = None,
        snap_fn: Callable[[torch.Tensor], torch.Tensor] = snap_to_exact_signed_perm,
    ) -> torch.Tensor:
        """Runs Swap-Box prefix scan over `G: [B, T, W, d_rot, d_rot]` -> `U: [B, T, W, d_rot, d_rot]`."""
        cfg = self.config
        eff_prec = cfg.precision if precision_override is None else str(precision_override)
        G_bw = G.permute(0, 2, 1, 3, 4)  # [B, W, T, d, d]
        if cfg.use_chunk_parallel_scan:
            U_bw = chunk_parallel_group_scan(
                G_bw,
                snap_chunk_size=snap_c,
                snap_mode=cfg.snap_mode,
                boundary_mask=boundary_mask,
                snap_fn=snap_fn,
                precision=eff_prec,
                training=self.training,
                scan_chunk_size=cfg.scan_chunk_size,
            )
        else:
            # Matches exp9:221-238 exact path when snap_mode == "token"
            if snap_c is not None and snap_c > 0 and cfg.snap_mode in ("token", "fixed_chunk"):
                U_bw = chunk_parallel_group_scan(
                    G_bw,
                    snap_chunk_size=snap_c,
                    snap_mode="token",
                    boundary_mask=None,
                    snap_fn=snap_fn,
                    precision=eff_prec,
                    training=self.training,
                    scan_chunk_size=snap_c,
                )
            else:
                U_bw = sequential_group_scan(
                    G_bw,
                    snap_chunk_size=snap_c,
                    snap_mode=cfg.snap_mode,
                    boundary_mask=boundary_mask,
                    snap_fn=snap_fn,
                    precision=eff_prec,
                    training=self.training,
                )
        return U_bw.permute(0, 2, 1, 3, 4).to(G.dtype)

    def _run_delta_scan(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        q: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        cfg = self.config
        eff_prec = cfg.precision if precision_override is None else str(precision_override)
        if cfg.use_chunk_parallel_scan:
            return chunk_parallel_delta_scan(
                k,
                v,
                q,
                alpha,
                beta,
                precision=eff_prec,
                training=self.training,
                chunk_size=cfg.scan_chunk_size,
            )
        return sequential_delta_scan(
            k,
            v,
            q,
            alpha,
            beta,
            precision=eff_prec,
            training=self.training,
        )

    def _forward_householder_clk_gear(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        snap_c: int | None,
        disable_tracker: bool,
        pad_mask: torch.Tensor | None,
        boundary_mask: torch.Tensor | None,
        eff_prec: str,
        ov: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        cfg = self.config
        H = self.n_heads
        W = self.n_wreath_heads
        d_h = self.d_head

        reg_clk = x.new_zeros(())
        reg_ortho = x.new_zeros(())
        reg_clk_o12 = x.new_zeros(())
        reg_cbeta = x.new_zeros(())
        clk_prob_err = x.new_zeros(())

        if not disable_tracker:
            ns = float(ov.get("clk_noise_std", 0.0))
            hb_dz = float(ov.get("clk_hb_deadzone", 0.0))
            default_cb_dz = (
                0.0 if cfg.clk_beta_deadzone is None else float(cfg.clk_beta_deadzone)
            )
            cb_dz = float(ov.get("clk_beta_deadzone", default_cb_dz))
            o12_w = float(ov.get("clk_o12_weight", cfg.clk_o12_weight))
            trap_w = float(ov.get("clk_anti_trap_weight", cfg.clk_anti_trap_weight))
            cbeta_sp_w = float(
                ov.get("clk_beta_sparsity_weight", cfg.clk_beta_sparsity_weight)
            )
            max1_w = float(ov.get("clk_beta_max1_weight", cfg.clk_beta_max1_weight))

            raw_k = self.c_hh_k(h).float().view(B, T, self.clk_gear_reflections, self.clk_gear_dim)
            raw_b = self.c_hh_b(h).float()
            if self.training and ns > 0.0:
                raw_k = raw_k + torch.randn_like(raw_k) * ns
                raw_b = raw_b + torch.randn_like(raw_b) * ns

            n_blocks = self.clk_gear_dim // 2
            rk_blk = raw_k.reshape(B, T, n_blocks, -1, 2)
            half_k = max(1, rk_blk.shape[3] // 2)
            u_2d = F.normalize(rk_blk[:, :, :, :half_k].sum(dim=3), dim=-1, eps=1e-6)
            v_2d = F.normalize(rk_blk[:, :, :, half_k:].sum(dim=3), dim=-1, eps=1e-6)
            u_perp = torch.stack([-u_2d[..., 1], u_2d[..., 0]], dim=-1)
            dot_uv = (v_2d * u_2d).sum(dim=-1)
            dot_up = (v_2d * u_perp).sum(dim=-1)
            alpha_2d = torch.atan2(dot_up, dot_uv)

            rb_extra = (
                raw_b[:, :, n_blocks:].mean(dim=-1, keepdim=True)
                if raw_b.shape[-1] > n_blocks
                else None
            )
            g_in = raw_b[:, :, :n_blocks] + (0.5 * rb_extra if rb_extra is not None else 0.0)
            g_blk = (
                apply_deadzone_gate(g_in, zone=hb_dz, active=True)
                if hb_dz > 0.0
                else torch.sigmoid(g_in)
            )
            if pad_mask is not None:
                g_blk = g_blk * pad_mask.to(g_blk.dtype).view(B, T, 1)

            phi = g_blk * alpha_2d
            v_eff = torch.cos(phi).unsqueeze(-1) * u_2d + torch.sin(phi).unsqueeze(-1) * u_perp
            eye2 = torch.eye(2, device=h.device, dtype=torch.float32).view(1, 1, 1, 2, 2)
            Hu = eye2 - 2.0 * (u_2d.unsqueeze(-1) * u_2d.unsqueeze(-2))
            Hv = eye2 - 2.0 * (v_eff.unsqueeze(-1) * v_eff.unsqueeze(-2))
            R_blk = torch.matmul(Hv, Hu)  # Exact SO(2) via two 2D Householder reflections

            eye = torch.eye(
                self.clk_gear_dim, device=h.device, dtype=torch.float32
            ).view(1, 1, self.clk_gear_dim, self.clk_gear_dim)
            G = eye.expand(B, T, self.clk_gear_dim, self.clk_gear_dim).clone()
            for bm in range(n_blocks):
                s0 = 2 * bm
                G[:, :, s0 : s0 + 2, s0 : s0 + 2] = R_blk[:, :, bm]

            gtg = torch.matmul(G.transpose(-1, -2), G)
            ortho = ((gtg - eye) ** 2).mean(dim=(-2, -1))
            val = ortho
            G2 = torch.matmul(G, G)
            G4 = torch.matmul(G2, G2)
            G6 = torch.matmul(G4, G2)
            G12 = torch.matmul(G6, G6)
            dg = float(self.clk_gear_dim)
            diff1 = ((G - eye) ** 2).sum(dim=(-2, -1)) / dg
            o4 = ((G4 - eye) ** 2).sum(dim=(-2, -1)) / dg
            o6 = ((G6 - eye) ** 2).sum(dim=(-2, -1)) / dg
            o12 = ((G12 - eye) ** 2).sum(dim=(-2, -1)) / dg
            w_mv = (diff1 > 0.25).to(G.dtype)
            if pad_mask is not None:
                m_f = pad_mask.to(val.dtype)
                denom = m_f.sum().clamp(min=1.0)
                reg_clk = (val * m_f).sum() / denom
                ortho_m = ortho * m_f
                reg_ortho = ortho_m.sum(dim=1).mean() + ortho_m.amax(dim=1).mean()
                o12_m = o12 * m_f
                o12_loss = o12_m.sum(dim=1).mean() + o12_m.amax(dim=1).mean()
                w_mv = w_mv * m_f
                hb_mean = (g_blk * m_f.unsqueeze(-1)).sum() / (denom * float(n_blocks))
            else:
                reg_clk = val.mean()
                reg_ortho = ortho.sum(dim=1).mean() + ortho.amax(dim=1).mean()
                o12_loss = o12.sum(dim=1).mean() + o12.amax(dim=1).mean()
                hb_mean = g_blk.mean()
            if o12_w > 0.0:
                reg_clk_o12 = reg_clk_o12 + o12_w * o12_loss
            if trap_w > 0.0:
                w_sum_raw = w_mv.sum()
                has_mv = (w_sum_raw > 0.5).to(G.dtype)
                anti_o4_tok = F.relu(0.55 - o4.float()) * w_mv.float()
                anti_o4 = anti_o4_tok.sum(dim=1).mean() + anti_o4_tok.amax(dim=1).mean()
                o6_mv = torch.where(
                    w_mv > 0.5,
                    o6.float(),
                    o6.new_full((), -1.0, dtype=torch.float32),
                )
                o6_sorted, _ = torch.sort(o6_mv, dim=1, descending=True)
                k_seq = (0.58 * w_mv.float().sum(dim=1, keepdim=True)).clamp(min=1.0)
                t_idx = torch.arange(T, device=o6.device, dtype=torch.float32).view(1, T)
                keep_top = ((t_idx < k_seq) & (o6_sorted >= 0.0)).to(torch.float32)
                anti_o6_tok = F.relu(0.55 - o6_sorted.clamp(min=0.0)) * keep_top
                anti_o6 = anti_o6_tok.sum(dim=1).mean() + anti_o6_tok.amax(dim=1).mean()
                anti_trap = has_mv * (anti_o4 + anti_o6).to(G.dtype)
                reg_clk_o12 = reg_clk_o12 + trap_w * anti_trap + 0.015 * hb_mean.to(G.dtype)
            clk_prob_err = (
                o12.mean().detach()
                if (o12_w > 0.0 or cfg.clk_o12_weight > 0.0)
                else ortho.mean().detach()
            )

            Uc = sequential_group_scan(
                G.unsqueeze(1),
                snap_c,
                cfg.snap_mode,
                boundary_mask,
                snap_to_orthogonal,
                eff_prec,
                self.training,
            ).squeeze(1).to(h.dtype)

            k = F.normalize(self.c_k(h), dim=-1)
            v = self.c_v(h)
            bt = apply_deadzone_gate(self.c_beta(h).float(), zone=cb_dz, active=(cb_dz > 0.0))
            if pad_mask is not None:
                bt = bt * pad_mask.to(bt.dtype).unsqueeze(-1)

            cum_prev = (torch.cumsum(bt.detach(), dim=1) - bt.detach()).clamp(0.0, 1.0)
            rp = bt * cum_prev
            if pad_mask is not None:
                bt_m = bt * pad_mask.to(bt.dtype).unsqueeze(-1)
                rp = rp * pad_mask.to(rp.dtype).unsqueeze(-1)
                sp_mean = (bt_m.sum(dim=1) - bt_m.amax(dim=1)).mean()
            else:
                sp_mean = (bt.sum(dim=1) - bt.amax(dim=1)).mean()
            reg_cbeta = rp.sum(dim=1).mean() + rp.amax(dim=1).mean()
            if max1_w > 0.0:
                bt_rst = bt[:, 1:] if T > 1 else bt
                max1_pen = ((1.0 - bt_rst.amax(dim=1)) ** 2).mean()
                reg_cbeta = reg_cbeta + max1_w * max1_pen
            if cbeta_sp_w > 0.0:
                reg_cbeta = reg_cbeta + cbeta_sp_w * sp_mean

            probes_norm = F.normalize(self.c_probes, dim=-1)
            if eff_prec != "fp32":
                k = cast_precision(k, eff_prec, use_ste=self.training)
                v = cast_precision(v, eff_prec, use_ste=self.training)
                bt = cast_precision(bt, eff_prec, use_ste=self.training)
                probes_norm = cast_precision(probes_norm, eff_prec, use_ste=self.training)
                Uc = cast_precision(Uc, eff_prec, use_ste=self.training)

            S = torch.zeros(
                (B, self.clk_gear_v_dim, self.clk_gear_dim),
                device=h.device,
                dtype=Uc.dtype,
            )
            outs = []
            for t in range(T):
                Ut = Uc[:, t]
                kt_eff = torch.einsum("bij,bi->bj", Ut, k[:, t])
                b_t = bt[:, t].unsqueeze(-1)
                new_w = torch.einsum("bv,bg->bvg", v[:, t], kt_eff)
                S = (1.0 - b_t) * S + b_t * new_w
                if eff_prec != "fp32":
                    S = cast_precision(S, eff_prec, use_ste=self.training)
                pt_eff = torch.einsum("bij,ri->brj", Ut, probes_norm)
                outs.append(
                    torch.einsum("bvg,brg->brv", S, pt_eff).reshape(B, -1).to(h.dtype)
                )
            y = self.c_out(torch.stack(outs, dim=1))
        else:
            y = x.new_zeros((B, T, D))

        if H > W:
            h_c = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
            h_gates = h_c if cfg.use_conv_in_gates else h
            q_c, k_c, v_c = self.qkv(h_c).chunk(3, dim=-1)
            q_std = F.normalize(q_c.view(B, T, H, d_h)[:, :, W:], dim=-1)
            k_std = F.normalize(k_c.view(B, T, H, d_h)[:, :, W:], dim=-1)
            v_std = v_c.view(B, T, H, d_h)[:, :, W:]
            alpha = apply_alpha_gate(
                self.alpha_proj(h_gates),
                zone=cfg.alpha_deadzone,
                mode=cfg.alpha_deadzone_mode,
            )[:, :, W:]
            if cfg.std_alpha_max is not None:
                alpha = alpha.clamp(max=float(cfg.std_alpha_max))
            beta = torch.sigmoid(self.beta_proj(h_gates)[:, :, W:])
            if pad_mask is not None:
                beta = beta * pad_mask.to(beta.dtype).unsqueeze(-1)
                alpha = torch.where(pad_mask.unsqueeze(-1), alpha, torch.ones_like(alpha))
            y_std = self._run_delta_scan(
                k_std, v_std, q_std, alpha, beta, precision_override=eff_prec
            ).reshape(B, T, (H - W) * d_h)
            y = y + F.pad(y_std, (W * d_h, 0))

        self.last_reg_clk = reg_clk
        self.last_reg_swap = x.new_zeros(())
        self.last_reg_cbeta = reg_cbeta
        self.last_clk_ortho = reg_ortho
        self.last_clk_o12 = reg_clk_o12
        self.last_swap_neg_mean = x.new_zeros(())
        self.last_clk_ent = x.new_zeros(())
        self.last_clk_prob_err = clk_prob_err

        x = x + self.out_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x, reg_clk + float(cfg.clk_ortho_weight) * reg_ortho + reg_clk_o12

    def forward(
        self,
        x: torch.Tensor,
        snap_c: int | None = None,
        disable_tracker: bool = False,
        pad_mask: torch.Tensor | None = None,
        boundary_mask: torch.Tensor | None = None,
        train_overrides: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        cfg = self.config
        H = self.n_heads
        W = self.n_wreath_heads
        d_h = self.d_head
        ov = train_overrides or {}

        def _ov(name: str, default: Any) -> Any:
            return ov.get(name, default)

        eff_prec = str(_ov("precision", cfg.precision))
        if eff_prec not in ("fp32", "bf16", "fp8_sim"):
            raise ValueError(f"Invalid precision override: {eff_prec!r}")

        h = self.norm1(x)
        if pad_mask is not None:
            h = h * pad_mask.to(h.dtype).unsqueeze(-1)
        if self.use_householder_clk_gear:
            return self._forward_householder_clk_gear(
                x,
                h,
                snap_c=snap_c,
                disable_tracker=disable_tracker,
                pad_mask=pad_mask,
                boundary_mask=boundary_mask,
                eff_prec=eff_prec,
                ov=ov,
            )
        h_c = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))

        h_w1 = h_c if cfg.use_conv_in_wreath else h
        h_gates = h_c if cfg.use_conv_in_gates else h

        q_c, k_c, v_c = self.qkv(h_c).chunk(3, dim=-1)
        q_c = q_c.view(B, T, H, d_h)
        k_c = k_c.view(B, T, H, d_h)
        v_c = v_c.view(B, T, H, d_h)

        # Un-smeared QKV for Wreath heads when use_conv_in_wreath=False
        if W > 0 and not cfg.use_conv_in_wreath:
            q_u, k_u, v_u = self.qkv(h).chunk(3, dim=-1)
            q_w_raw = q_u.view(B, T, H, d_h)[:, :, :W]
            k_w_raw = k_u.view(B, T, H, d_h)[:, :, :W]
            v_w = v_u.view(B, T, H, d_h)[:, :, :W]
        else:
            q_w_raw = q_c[:, :, :W]
            k_w_raw = k_c[:, :, :W]
            v_w = v_c[:, :, :W]

        alpha = apply_alpha_gate(
            self.alpha_proj(h_gates),
            zone=cfg.alpha_deadzone,
            mode=cfg.alpha_deadzone_mode,
        )
        if cfg.wreath_alpha_one and W > 0:
            alpha = torch.cat(
                [torch.ones_like(alpha[..., :W]), alpha[..., W:]], dim=-1
            )
        if cfg.std_alpha_max is not None:
            std_max = float(cfg.std_alpha_max)
            if W > 0:
                alpha = torch.cat(
                    [alpha[..., :W], alpha[..., W:].clamp(max=std_max)], dim=-1
                )
            else:
                alpha = alpha.clamp(max=std_max)

        eff_beta_dz = float(_ov("beta_deadzone", cfg.beta_deadzone))
        beta = apply_deadzone_gate(
            self.beta_proj(h_gates),
            zone=eff_beta_dz,
            active=(eff_beta_dz > 0.0 and W > 0),
        )
        if pad_mask is not None:
            m_bt = pad_mask.to(beta.dtype).unsqueeze(-1)
            beta = beta * m_bt
            alpha = torch.where(pad_mask.unsqueeze(-1), alpha, torch.ones_like(alpha))

        reg_clk = x.new_zeros(())
        reg_swap = x.new_zeros(())
        reg_addr = x.new_zeros(())
        reg_cbeta = x.new_zeros(())
        swap_neg_mean = x.new_zeros(())
        clk_ent = x.new_zeros(())
        clk_prob_err = x.new_zeros(())

        # Standard DeltaNet heads [W:]
        q_std = F.normalize(q_c[:, :, W:], dim=-1)
        k_std = F.normalize(k_c[:, :, W:], dim=-1)
        v_std = v_c[:, :, W:]

        if W > 0 and cfg.clock_state_mode == "dedicated_crt_dials" and cfg.decoupled_clock_channel:
            # ---- Dedicated Decoupled Swap Box + Prime-Power CRT Dials ----
            swap_heads_cfg = (
                cfg.layer_swap_heads[self.layer_idx]
                if (cfg.layer_swap_heads is not None and self.layer_idx < len(cfg.layer_swap_heads))
                else cfg.n_wreath_swap_heads
            )
            S_w = W if swap_heads_cfg is None else int(swap_heads_cfg)
            C_start = 0 if swap_heads_cfg is None else S_w

            if S_w > 0:
                k_swap = F.normalize(k_w_raw[:, :, :S_w, : self.d_rot], dim=-1)
                q_swap = F.normalize(q_w_raw[:, :, :S_w, : self.d_rot], dim=-1)
                if not disable_tracker:
                    if cfg.addr_deadzone > 0.0:
                        k_swap = apply_address_deadzone(
                            k_swap,
                            active=True,
                            hard_snap=cfg.addr_hard_snap,
                            thresh=cfg.addr_deadzone,
                        )
                        q_swap = apply_address_deadzone(
                            q_swap,
                            active=True,
                            hard_snap=cfg.addr_hard_snap,
                            thresh=cfg.addr_deadzone,
                        )
                    if cfg.use_addr_valley:
                        k_raw_norm = F.normalize(k_w_raw[:, :, :S_w, : self.d_rot], dim=-1)
                        addr_tok = beta[:, :, :S_w].detach() * (
                            1.0 - (k_raw_norm ** 4).sum(dim=-1)
                        )
                        if pad_mask is not None:
                            m_f = pad_mask.to(addr_tok.dtype).unsqueeze(-1)
                            reg_addr = (addr_tok * m_f).sum() / (
                                m_f.sum().clamp(min=1.0) * float(S_w)
                            )
                        else:
                            reg_addr = addr_tok.mean()

                    G_all, _ = self._compute_swap_matrices(
                        h_w1, pad_mask, hb_deadzone_override=_ov("hb_deadzone", None)
                    )
                    G = G_all[:, :, :S_w]
                    neg_tok = F.relu(-G).mean(dim=(-2, -1))
                    if pad_mask is not None:
                        m_f = pad_mask.to(neg_tok.dtype).unsqueeze(-1)
                        neg_masked = neg_tok * m_f
                        swap_neg_mean = neg_masked.sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
                    else:
                        neg_masked = neg_tok
                        swap_neg_mean = neg_tok.mean()

                    eff_nonneg_w = float(_ov("swap_nonneg_weight", cfg.swap_nonneg_weight))
                    eff_swap_pull_w = float(_ov("swap_snap_pull_weight", cfg.swap_snap_pull_weight))
                    use_swap_pull = bool(
                        _ov(
                            "swap_use_snap_pull",
                            cfg.use_snap_pull if cfg.swap_use_snap_pull is None else cfg.swap_use_snap_pull,
                        )
                    )
                    if use_swap_pull:
                        G_snap = (
                            snap_to_exact_unsigned_perm(G)
                            if eff_nonneg_w > 0.0
                            else snap_to_exact_signed_perm(G)
                        ).detach()
                        swap_tok = ((G - G_snap) ** 2).mean(dim=(-2, -1))
                    else:
                        pm1_tok = (self.d_rot - (G ** 4).sum(dim=(-2, -1))) / float(self.d_rot)
                        if cfg.use_ortho_valley:
                            ortho_tok = (((G ** 2).sum(dim=-1) - 1.0) ** 2).mean(dim=-1)
                            swap_tok = ortho_tok + pm1_tok
                        else:
                            swap_tok = pm1_tok
                    if pad_mask is not None:
                        m_f = pad_mask.to(swap_tok.dtype).unsqueeze(-1)
                        reg_swap = (swap_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
                    else:
                        reg_swap = swap_tok.mean()
                    if eff_nonneg_w > 0.0:
                        reg_neg_loss = neg_masked.sum(dim=1).mean() + neg_masked.amax(dim=1).mean()
                        reg_swap = reg_swap + eff_nonneg_w * reg_neg_loss
                    if eff_swap_pull_w > 0.0:
                        G_snap_u = snap_to_exact_unsigned_perm(G).detach()
                        pull_s_tok = ((G - G_snap_u) ** 2).mean(dim=(-2, -1)) + 2.0 * (
                            G - G_snap_u
                        ).abs().mean(dim=(-2, -1))
                        if pad_mask is not None:
                            pull_s_tok = pull_s_tok * pad_mask.to(pull_s_tok.dtype).unsqueeze(-1)
                        reg_swap_pull = (
                            pull_s_tok.sum(dim=1).mean()
                            + pull_s_tok.amax(dim=1).mean()
                            + pull_s_tok.amax(dim=(1, 2)).mean()
                        )
                        reg_swap = reg_swap + eff_swap_pull_w * reg_swap_pull
                    eff_sbeta_w = float(_ov("swap_beta_sparsity_weight", cfg.swap_beta_sparsity_weight))
                    if eff_sbeta_w > 0.0:
                        b_w = beta[:, :, :S_w]
                        if pad_mask is not None:
                            m_f = pad_mask.to(b_w.dtype).unsqueeze(-1)
                            reg_sbeta = (b_w * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(S_w))
                        else:
                            reg_sbeta = b_w.mean()
                        reg_swap = reg_swap + eff_sbeta_w * reg_sbeta
                    swap_snap_fn = (
                        snap_to_exact_unsigned_perm
                        if eff_nonneg_w > 0.0
                        else snap_to_exact_signed_perm
                    )
                    U_swap = self._run_swap_scan(
                        G,
                        snap_c,
                        boundary_mask,
                        precision_override=eff_prec,
                        snap_fn=swap_snap_fn,
                    )
                    bk_eff = torch.einsum("btwij,btwi->btwj", U_swap, k_swap)
                    bq_eff = torch.einsum("btwij,btwi->btwj", U_swap, q_swap)
                else:
                    bk_eff = k_swap
                    bq_eff = q_swap

                y_swap = self._run_delta_scan(
                    bk_eff,
                    v_w[:, :, :S_w],
                    bq_eff,
                    alpha[:, :, :S_w],
                    beta[:, :, :S_w],
                    precision_override=eff_prec,
                )  # [B, T, S_w, d_head]
            else:
                y_swap = v_w.new_zeros((B, T, 0, d_h))

            C_w = W - C_start
            if not disable_tracker and C_w > 0:
                D_dials = self.n_dials
                use_clk_pull = (
                    cfg.use_snap_pull
                    if cfg.clk_use_snap_pull is None
                    else cfg.clk_use_snap_pull
                )
                eff_th_dz = float(_ov("clk_th_deadzone", cfg.clk_th_deadzone))
                if cfg.clk_discrete_basis:
                    eff_temp = max(1e-4, float(_ov("clk_discrete_temp", cfg.clk_discrete_temp)))
                    eff_ent_w = float(_ov("clk_entropy_weight", cfg.clk_entropy_weight))
                    eff_prob_pull_w = float(
                        _ov("clk_prob_snap_pull_weight", cfg.clk_prob_snap_pull_weight)
                    )
                    eff_k0_w = float(_ov("clk_k0_prior_weight", cfg.clk_k0_prior_weight))
                    h_th = h_w1 * float(cfg.wreath_gate_scale) if cfg.wreath_gate_scale != 1.0 else h_w1
                    logits_all = self.w_clk_logits(h_th).view(
                        B, T, W, sum(cfg.clock_moduli)
                    )[:, :, C_start:, :]
                    logits_splits = torch.split(logits_all, list(cfg.clock_moduli), dim=-1)
                    th_dials, ent_dials, pull_dials, k0_dials, perr_dials = [], [], [], [], []
                    for M_val, lg_m in zip(cfg.clock_moduli, logits_splits):
                        M_int = int(M_val)
                        p_m = F.softmax(lg_m.float() / eff_temp, dim=-1).to(h_w1.dtype)
                        k_signed = torch.tensor(
                            [k if k <= M_int // 2 else k - M_int for k in range(M_int)],
                            device=h_w1.device,
                            dtype=p_m.dtype,
                        )
                        angles_m = (2.0 * math.pi / float(M_int)) * k_signed
                        th_m = (p_m * angles_m).sum(dim=-1)
                        th_dials.append(th_m)

                        ent_m = -(p_m * torch.log(p_m.clamp(min=1e-8))).sum(dim=-1) / math.log(
                            float(M_int)
                        )
                        ent_dials.append(ent_m)

                        oh_m = F.one_hot(p_m.detach().argmax(dim=-1), num_classes=M_int).to(
                            p_m.dtype
                        )
                        pull_m = ((p_m - oh_m) ** 2).sum(dim=-1)
                        pull_dials.append(pull_m)
                        perr_dials.append(1.0 - p_m.detach().amax(dim=-1))
                        k0_dials.append(1.0 - p_m[..., 0])

                    th = torch.stack(th_dials, dim=-1)  # [B, T, C_w, D_dials]
                    if pad_mask is not None:
                        th = th * pad_mask.to(th.dtype).view(B, T, 1, 1)
                    if eff_th_dz > 0.0:
                        th_hard = torch.where(th.abs() < eff_th_dz, torch.zeros_like(th), th)
                        th = th + (th_hard - th).detach()

                    R_clk = rot2d(th)  # Exact SO(2)
                    ent_tok = torch.stack(ent_dials, dim=-1)
                    pull_tok = torch.stack(pull_dials, dim=-1)
                    k0_tok = torch.stack(k0_dials, dim=-1)
                    perr_tok = torch.stack(perr_dials, dim=-1)
                    if pad_mask is not None:
                        m_f = pad_mask.to(ent_tok.dtype).view(B, T, 1, 1)
                        denom_cd = m_f.sum().clamp(min=1.0) * float(C_w * D_dials)
                        reg_ent = (ent_tok * m_f).sum() / denom_cd
                        pull_masked = pull_tok * m_f
                        reg_pull = pull_masked.sum(dim=1).mean() + pull_masked.amax(dim=1).mean()
                        reg_k0 = (k0_tok * m_f).sum() / denom_cd
                        clk_prob_err = (perr_tok * m_f).sum() / denom_cd
                    else:
                        reg_ent = ent_tok.mean()
                        reg_pull = pull_tok.sum(dim=1).mean() + pull_tok.amax(dim=1).mean()
                        reg_k0 = k0_tok.mean()
                        clk_prob_err = perr_tok.mean()
                    clk_ent = reg_ent
                    reg_clk_base = (
                        eff_ent_w * reg_ent
                        + eff_prob_pull_w * reg_pull
                        + eff_k0_w * reg_k0
                    )
                else:
                    th_all, _ = self._compute_clock_angles(
                        h_w1, pad_mask, clk_th_deadzone_override=_ov("clk_th_deadzone", None)
                    )
                    th = th_all[:, :, C_start:]
                    M_vec_c = torch.tensor(
                        cfg.clock_moduli, device=h_w1.device, dtype=th.dtype
                    ).view(1, 1, 1, D_dials)
                    R_clk = rot2d(th)  # [B, T, C_w, D_dials, 2, 2]
                    if use_clk_pull:
                        clk_tok_list = []
                        for m_idx, M_val in enumerate(cfg.clock_moduli):
                            step_rad = 2.0 * math.pi / float(M_val)
                            k_max = float(math.floor(math.pi / step_rad + 1e-6))
                            th_m = th[:, :, :, m_idx]
                            th_snap = torch.clamp(torch.round(th_m / step_rad), -k_max, k_max) * step_rad
                            clk_tok_list.append((th_m - th_snap.detach()) ** 2)
                        clk_tok = torch.stack(clk_tok_list, dim=-1)
                    else:
                        clk_tok = 0.5 * (1.0 - torch.cos(M_vec_c * th))
                    if pad_mask is not None:
                        m_f = pad_mask.to(clk_tok.dtype).view(B, T, 1, 1)
                        reg_clk_base = (clk_tok * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(C_w * D_dials))
                    else:
                        reg_clk_base = clk_tok.mean()

                u_clk_dials = []
                for m_idx, M_val in enumerate(cfg.clock_moduli):
                    R_m = R_clk[:, :, :, m_idx].permute(0, 2, 1, 3, 4)  # [B, C_w, T, 2, 2]
                    snap_m = lambda U_in, _M=int(M_val): snap_rot2d_m(U_in, M=_M)
                    if cfg.use_chunk_parallel_scan:
                        U_m = chunk_parallel_group_scan(
                            R_m,
                            snap_chunk_size=snap_c,
                            snap_mode=cfg.snap_mode,
                            boundary_mask=boundary_mask,
                            snap_fn=snap_m,
                            precision=eff_prec,
                            training=self.training,
                            scan_chunk_size=cfg.scan_chunk_size,
                        )
                    else:
                        U_m = sequential_group_scan(
                            R_m,
                            snap_chunk_size=snap_c,
                            snap_mode=cfg.snap_mode,
                            boundary_mask=boundary_mask,
                            snap_fn=snap_m,
                            precision=eff_prec,
                            training=self.training,
                        )
                    u_clk_dials.append(U_m.permute(0, 2, 1, 3, 4))  # [B, T, C_w, 2, 2]
                U_clk = torch.stack(u_clk_dials, dim=3).to(h_w1.dtype)  # [B, T, C_w, D_dials, 2, 2]

                h_clk_g = (
                    (h_c if cfg.clk_use_conv_in_gates else h)
                    if cfg.clk_use_conv_in_gates is not None
                    else h_gates
                )
                h_cb = h_clk_g * float(cfg.clk_beta_gate_scale) if cfg.clk_beta_gate_scale != 1.0 else h_clk_g
                phi = cfg.max_clk_angle * torch.tanh(self.w_clk_phi(h_clk_g)).view(
                    B, T, W, D_dials
                )[:, :, C_start:]
                default_cb_dz = (
                    cfg.beta_deadzone if cfg.clk_beta_deadzone is None else float(cfg.clk_beta_deadzone)
                )
                cb_zone = float(_ov("clk_beta_deadzone", default_cb_dz))
                c_beta = apply_deadzone_gate(
                    self.w_clk_beta(h_cb).view(B, T, W, D_dials)[:, :, C_start:],
                    zone=cb_zone,
                    active=(cb_zone > 0.0),
                )
                if pad_mask is not None:
                    c_beta = c_beta * pad_mask.to(c_beta.dtype).view(B, T, 1, 1)

                M_vec = torch.tensor(
                    cfg.clock_moduli, device=h_w1.device, dtype=phi.dtype
                ).view(1, 1, 1, D_dials)
                phi_tok = c_beta.detach() * 0.5 * (1.0 - torch.cos(M_vec * phi))
                if pad_mask is not None:
                    m_f = pad_mask.to(phi_tok.dtype).view(B, T, 1, 1)
                    reg_phi = (phi_tok * m_f).sum() / (
                        m_f.sum().clamp(min=1.0) * float(C_w * D_dials)
                    )
                    reg_cbeta = (c_beta * m_f).sum() / (
                        m_f.sum().clamp(min=1.0) * float(C_w * D_dials)
                    )
                else:
                    reg_phi = phi_tok.mean()
                    reg_cbeta = c_beta.mean()
                reg_clk = reg_clk_base + reg_phi
                eff_cb_l1_w = float(_ov("clk_beta_sparsity_weight", cfg.clk_beta_sparsity_weight))
                if eff_cb_l1_w > 0.0:
                    if cfg.clk_beta_bimodal_l1_ratio > 0.0:
                        cb_val = torch.minimum(c_beta, 1.0 - c_beta) + float(cfg.clk_beta_bimodal_l1_ratio) * c_beta
                    elif use_clk_pull:
                        cb_val = torch.minimum(c_beta, 1.0 - c_beta)
                    else:
                        cb_val = c_beta
                    if pad_mask is not None:
                        m_f = pad_mask.to(cb_val.dtype).view(B, T, 1, 1)
                        reg_cb_v = (cb_val * m_f).sum() / (m_f.sum().clamp(min=1.0) * float(C_w * D_dials))
                    else:
                        reg_cb_v = cb_val.mean()
                    reg_clk = reg_clk + eff_cb_l1_w * reg_cb_v
                eff_cb_reset_w = float(
                    _ov("clk_beta_beyond_first_weight", cfg.clk_beta_beyond_first_weight)
                )
                if eff_cb_reset_w > 0.0:
                    cum_prev = (torch.cumsum(c_beta.detach(), dim=1) - c_beta.detach()).clamp(0.0, 1.0)
                    reset_pen = c_beta * cum_prev
                    if pad_mask is not None:
                        reset_pen = reset_pen * pad_mask.to(reset_pen.dtype).view(B, T, 1, 1)
                    reg_reset = (
                        reset_pen.sum(dim=1).mean()
                        + reset_pen.amax(dim=1).mean()
                        + 0.25 * reset_pen.amax()
                    )
                    reg_clk = reg_clk + eff_cb_reset_w * reg_reset
                eff_cb_sum_w = float(
                    _ov("clk_beta_sum_sparsity_weight", cfg.clk_beta_sum_sparsity_weight)
                )
                if eff_cb_sum_w > 0.0:
                    cb_masked = (
                        c_beta * pad_mask.to(c_beta.dtype).view(B, T, 1, 1)
                        if (pad_mask is not None)
                        else c_beta
                    )
                    reg_clk = reg_clk + eff_cb_sum_w * cb_masked.sum(dim=1).mean()
                if cfg.clk_th_l2_weight > 0.0:
                    if pad_mask is not None:
                        m_f = pad_mask.to(th.dtype).view(B, T, 1, 1)
                        reg_th_l2 = ((th ** 2) * m_f).sum() / (
                            m_f.sum().clamp(min=1.0) * float(C_w * D_dials)
                        )
                    else:
                        reg_th_l2 = (th ** 2).mean()
                    reg_clk = reg_clk + float(cfg.clk_th_l2_weight) * reg_th_l2

                reset_hand = torch.stack([torch.cos(phi), torch.sin(phi)], dim=-1)
                w_hand = torch.einsum("btwdji,btwdj->btwdi", U_clk, reset_hand)

                init_hand = torch.zeros(
                    (B, C_w * D_dials, 2), device=h_w1.device, dtype=h_w1.dtype
                )
                init_hand[..., 0] = 1.0
                cb_flat = c_beta.reshape(B, T, C_w * D_dials)
                wh_flat = w_hand.reshape(B, T, C_w * D_dials, 2)
                if cfg.use_chunk_parallel_scan:
                    S_clk_flat = chunk_parallel_scalar_affine_scan(
                        cb_flat,
                        wh_flat,
                        init_hand,
                        precision=eff_prec,
                        training=self.training,
                        chunk_size=cfg.scan_chunk_size,
                    )
                else:
                    S_clk_flat = sequential_scalar_affine_scan(
                        cb_flat,
                        wh_flat,
                        init_hand,
                        precision=eff_prec,
                        training=self.training,
                    )
                S_clk = S_clk_flat.view(B, T, C_w, D_dials, 2).to(h_w1.dtype)
                cur_hand = torch.einsum("btwdij,btwdj->btwdi", U_clk, S_clk)
                if cfg.clk_out_mlp:
                    cur_hand = F.normalize(cur_hand, dim=-1, eps=1e-6)
                y_clk = self.clk_out_proj(cur_hand.reshape(B, T, C_w, 2 * D_dials))
                if swap_heads_cfg is None:
                    y_w = y_swap + y_clk
                else:
                    y_w = torch.cat([y_swap, y_clk], dim=2)
            else:
                if swap_heads_cfg is None:
                    y_w = y_swap
                else:
                    y_w = torch.cat([y_swap, v_w.new_zeros((B, T, C_w, d_h))], dim=2)

            if H > W:
                y_std = self._run_delta_scan(
                    k_std,
                    v_std,
                    q_std,
                    alpha[:, :, W:],
                    beta[:, :, W:],
                    precision_override=eff_prec,
                )
                y_all = torch.cat([y_w, y_std], dim=2)
            else:
                y_all = y_w

        else:
            # ---- Unified S-matrix path (exp9d_baseline / entangled_s / split_norm_s / pure deltanet) ----
            if W > 0 and not disable_tracker:
                split_norm = cfg.decoupled_clock_channel or (
                    cfg.clock_state_mode == "split_norm_s"
                )
                if split_norm:
                    k_swap_raw = F.normalize(k_w_raw[..., : self.d_rot], dim=-1)
                    q_swap_raw = F.normalize(q_w_raw[..., : self.d_rot], dim=-1)
                    k_tail_raw = F.normalize(k_w_raw[..., self.d_rot :], dim=-1)
                    q_tail_raw = F.normalize(q_w_raw[..., self.d_rot :], dim=-1)
                    scale = 1.0 / math.sqrt(2.0) if d_h > self.d_rot else 1.0
                else:
                    k_w_norm = F.normalize(k_w_raw, dim=-1)
                    q_w_norm = F.normalize(q_w_raw, dim=-1)
                    k_swap_raw = k_w_norm[..., : self.d_rot]
                    q_swap_raw = q_w_norm[..., : self.d_rot]
                    k_tail_raw = k_w_norm[..., self.d_rot :]
                    q_tail_raw = q_w_norm[..., self.d_rot :]
                    scale = 1.0

                if cfg.addr_deadzone > 0.0:
                    k_swap = apply_address_deadzone(
                        k_swap_raw,
                        active=True,
                        hard_snap=cfg.addr_hard_snap,
                        thresh=cfg.addr_deadzone,
                    )
                    q_swap = apply_address_deadzone(
                        q_swap_raw,
                        active=True,
                        hard_snap=cfg.addr_hard_snap,
                        thresh=cfg.addr_deadzone,
                    )
                else:
                    k_swap, q_swap = k_swap_raw, q_swap_raw

                if cfg.use_addr_valley:
                    k_unit = F.normalize(k_w_raw[..., : self.d_rot], dim=-1)
                    addr_tok = beta[:, :, :W].detach() * (1.0 - (k_unit ** 4).sum(dim=-1))
                    if pad_mask is not None:
                        m_f = pad_mask.to(addr_tok.dtype).unsqueeze(-1)
                        reg_addr = (addr_tok * m_f).sum() / (
                            m_f.sum().clamp(min=1.0) * float(W)
                        )
                    else:
                        reg_addr = addr_tok.mean()

                # Gear B: Clock rotation on trailing pairs [d_rot:]
                th, reg_clk = self._compute_clock_angles(
                    h_w1, pad_mask, clk_th_deadzone_override=_ov("clk_th_deadzone", None)
                )
                phi = self._accumulate_phi(th, snap_c, boundary_mask)
                D_dials = self.n_dials
                tail_dim = d_h - self.d_rot
                n_pairs = tail_dim // 2
                if n_pairs > 0:
                    paired_dim = 2 * n_pairs
                    k_paired = k_tail_raw[..., :paired_dim]
                    q_paired = q_tail_raw[..., :paired_dim]
                    k_pairs0, k_pairs1 = k_paired[..., 0::2], k_paired[..., 1::2]
                    q_pairs0, q_pairs1 = q_paired[..., 0::2], q_paired[..., 1::2]
                    if D_dials == 1:
                        c = torch.cos(phi).squeeze(-1).unsqueeze(-1)
                        s = torch.sin(phi).squeeze(-1).unsqueeze(-1)
                    else:
                        # Partition trailing 2D planes across CRT dials
                        dial_map = [
                            (p * D_dials) // n_pairs for p in range(n_pairs)
                        ]
                        phi_pairs = phi[..., dial_map]  # [B, T, W, n_pairs]
                        c, s = torch.cos(phi_pairs), torch.sin(phi_pairs)
                    k_paired_rot = torch.stack(
                        [c * k_pairs0 - s * k_pairs1, s * k_pairs0 + c * k_pairs1],
                        dim=-1,
                    ).reshape_as(k_paired)
                    q_paired_rot = torch.stack(
                        [c * q_pairs0 - s * q_pairs1, s * q_pairs0 + c * q_pairs1],
                        dim=-1,
                    ).reshape_as(q_paired)
                    if paired_dim < tail_dim:
                        k_tail_rot = torch.cat(
                            [k_paired_rot, k_tail_raw[..., paired_dim:]], dim=-1
                        )
                        q_tail_rot = torch.cat(
                            [q_paired_rot, q_tail_raw[..., paired_dim:]], dim=-1
                        )
                    else:
                        k_tail_rot, q_tail_rot = k_paired_rot, q_paired_rot
                else:
                    k_tail_rot, q_tail_rot = k_tail_raw, q_tail_raw

                # Gear A: Householder Swap-Box on [:d_rot]
                G, reg_swap = self._compute_swap_matrices(
                    h_w1, pad_mask, hb_deadzone_override=_ov("hb_deadzone", None)
                )
                U = self._run_swap_scan(
                    G, snap_c, boundary_mask, precision_override=eff_prec
                )
                k4_rot = torch.einsum("btwij,btwi->btwj", U, k_swap)
                q4_rot = torch.einsum("btwij,btwi->btwj", U, q_swap)

                k_w = torch.cat([k4_rot * scale, k_tail_rot * scale], dim=-1)
                q_w = torch.cat([q4_rot * scale, q_tail_rot * scale], dim=-1)

                k_all = torch.cat([k_w, k_std], dim=2) if H > W else k_w
                q_all = torch.cat([q_w, q_std], dim=2) if H > W else q_w
                v_all = torch.cat([v_w, v_std], dim=2) if H > W else v_w
            else:
                if W > 0:
                    q_w = F.normalize(q_w_raw, dim=-1)
                    k_w = F.normalize(k_w_raw, dim=-1)
                    k_all = torch.cat([k_w, k_std], dim=2) if H > W else k_w
                    q_all = torch.cat([q_w, q_std], dim=2) if H > W else q_w
                    v_all = torch.cat([v_w, v_std], dim=2) if H > W else v_w
                else:
                    k_all, q_all, v_all = k_std, q_std, v_std

            y_all = self._run_delta_scan(
                k_all, v_all, q_all, alpha, beta, precision_override=eff_prec
            )

        self.last_reg_clk = reg_clk
        self.last_reg_swap = reg_swap + reg_addr
        self.last_reg_cbeta = reg_cbeta
        self.last_swap_neg_mean = swap_neg_mean.detach()
        self.last_clk_ent = clk_ent.detach()
        self.last_clk_prob_err = clk_prob_err.detach()
        self.last_clk_ortho = x.new_zeros(())
        self.last_clk_o12 = x.new_zeros(())
        reg_loss = reg_clk + cfg.swap_reg_weight * (reg_swap + reg_addr)

        y = y_all.reshape(B, T, D)
        x = x + self.out_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x, reg_loss
