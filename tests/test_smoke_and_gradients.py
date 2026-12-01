"""M3 Suite 1: Public API, quantization, smoke forward/generation, and gradient-flow invariants."""

from __future__ import annotations

import math

import pytest
import torch

import exp10_decay_root_cause_ablations as exp10
import exp11_long_horizon_breakthroughs as exp11
import exp12_unified_bpe_stdlib as exp12
import wreath_v12
from wreath_v12 import (
    SPECIAL_TOKENS,
    TOKENIZER_SPECIAL_TOKENS,
    VOCAB_SIZE,
    Hybrid3to1WreathLM,
    OpLevelTokenizer,
    UnifiedTokenizer,
    WreathConfig,
    build_state_tracking_dataset,
    cast_precision,
    fp8_matmul,
    quantize_fp8_e4m3,
)


_LIN2_UNUSED_NONE_SUFFIXES = (
    "lin2.clk_out_proj.0.bias",
    "lin2.clk_out_proj.0.weight",
    "lin2.clk_out_proj.1.bias",
    "lin2.clk_out_proj.1.weight",
    "lin2.clk_out_proj.3.weight",
    "lin2.w_clk_beta.bias",
    "lin2.w_clk_beta.weight",
    "lin2.w_clk_phi.bias",
    "lin2.w_clk_phi.weight",
    "lin2.w_clk_th.bias",
    "lin2.w_clk_th.weight",
    "lin2.wreath_clk_gate",
    "lin2.wreath_swap_gate",
)
_LIN2_UNUSED_ZERO_NAMES = (
    "lin2.alpha_proj.bias",
    "lin2.alpha_proj.weight",
)


def _assert_grad_partition(
    model: Hybrid3to1WreathLM,
    items: list[dict],
    pad_id: int,
    *,
    return_probes: bool,
    expected_total: int,
    expected_active: int,
    expected_none: set[str],
    expected_zero: set[str],
) -> None:
    model.train()
    model.zero_grad(set_to_none=True)

    max_len = max(len(it["full_ids"]) for it in items)
    xb = torch.full((len(items), max_len), pad_id, dtype=torch.long)
    for b, it in enumerate(items):
        xb[b, : len(it["full_ids"])] = torch.tensor(it["full_ids"], dtype=torch.long)

    out = model.forward(xb, tracker_enabled=True, return_probes=return_probes)
    loss = out["logits"].float().pow(2).mean() + 0.1 * out["reg_loss"].float()
    if return_probes and model.config.enable_probes:
        loss = loss + model.state_probe_loss(out["hidden"].float(), items)
    loss.backward()

    named_params = list(model.named_parameters())
    assert len(named_params) == expected_total
    assert model.head.weight is model.emb.weight

    actual_none: set[str] = set()
    actual_zero: set[str] = set()
    actual_active: set[str] = set()

    for name, param in named_params:
        assert param.requires_grad
        if param.grad is None:
            actual_none.add(name)
            continue
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
        if float(param.grad.abs().sum().item()) == 0.0:
            actual_zero.add(name)
        else:
            actual_active.add(name)

    assert actual_none == expected_none
    assert actual_zero == expected_zero
    assert len(actual_active) == expected_active
    assert "emb.weight" in actual_active


def test_public_exports_and_special_tokens() -> None:
    exports = wreath_v12.__all__
    assert len(exports) == 60
    assert len(set(exports)) == 60
    for symbol in exports:
        assert hasattr(wreath_v12, symbol), f"Missing exported symbol: {symbol}"

    assert VOCAB_SIZE == 23
    assert len(SPECIAL_TOKENS) == 23
    assert len(TOKENIZER_SPECIAL_TOKENS) == 3
    assert TOKENIZER_SPECIAL_TOKENS == ("<PAD>", "<BOS>", "<EOS>")


def test_wreath_config_presets_and_validation() -> None:
    cfg_crt = WreathConfig.reflection_crt()
    assert cfg_crt.wreath_mode == "reflection_crt"
    assert cfg_crt.use_wreath is True
    assert cfg_crt.clock_moduli == (4, 3)
    assert cfg_crt.n_reflections == 2
    assert cfg_crt.alpha_deadzone_mode == "upper"
    assert math.isclose(cfg_crt.max_clk_angle, 1.15 * math.pi, rel_tol=1e-6)

    cfg_e9d = WreathConfig.exp9d_baseline()
    assert cfg_e9d.wreath_mode == "exp9d_baseline"
    assert cfg_e9d.n_reflections == 1
    assert cfg_e9d.bound_hb_by_gate is True
    assert cfg_e9d.bound_clk_by_gate is True
    assert cfg_e9d.use_conv_in_wreath is True

    cfg_dn = WreathConfig.deltanet()
    assert cfg_dn.wreath_mode == "deltanet"
    assert cfg_dn.use_wreath is False
    assert cfg_dn.n_wreath_heads == 0

    cfg_custom = WreathConfig(
        wreath_mode="custom",
        d_model=64,
        n_heads=4,
        n_wreath_heads=2,
        precision="bf16",
    )
    assert cfg_custom.wreath_mode == "custom"
    assert cfg_custom.precision == "bf16"

    with pytest.raises(ValueError):
        WreathConfig(wreath_mode="invalid_mode")
    with pytest.raises(ValueError):
        WreathConfig(precision="fp16")


def test_quantization_fp8_e4m3_matmul_and_cast_precision() -> None:
    vals = torch.tensor(
        [0.0, -0.0, 1.0, -3.75, 1e-4, 1000.0, -1000.0, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
    )
    q = quantize_fp8_e4m3(vals, use_ste=False)
    assert q[0].item() == 0.0
    assert q[1].item() == 0.0
    assert q[5].item() == 448.0
    assert q[6].item() == -448.0
    assert q[7].item() == 448.0
    assert q[8].item() == -448.0
    assert torch.isnan(q[9]).item()
    assert torch.isfinite(q[:9]).all()

    # STE backward passes upstream gradient unchanged
    x = torch.tensor([[1.25, -2.5], [0.5, 500.0]], dtype=torch.float32, requires_grad=True)
    y = quantize_fp8_e4m3(x, use_ste=True)
    w = torch.tensor([[2.0, -3.0], [4.0, 0.5]], dtype=torch.float32)
    (y * w).sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad, w)

    # Non-STE uses raw piecewise-constant rounding (zero gradient, unlike STE identity)
    x_no_ste = torch.tensor([1.5, -2.5], dtype=torch.float32, requires_grad=True)
    y_no_ste = quantize_fp8_e4m3(x_no_ste, use_ste=False)
    y_no_ste.sum().backward()
    assert x_no_ste.grad is not None
    assert torch.allclose(x_no_ste.grad, torch.zeros_like(x_no_ste))

    # fp8_matmul finite output and STE gradient to both operands
    a = torch.randn(2, 4, requires_grad=True)
    b = torch.randn(4, 3, requires_grad=True)
    prod = fp8_matmul(a, b, use_ste=True)
    assert prod.shape == (2, 3)
    assert torch.isfinite(prod).all()
    prod.sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    assert b.grad is not None and torch.isfinite(b.grad).all() and b.grad.abs().sum() > 0

    # cast_precision across all valid modes + rejection on invalid
    base = torch.randn(3, 3, dtype=torch.float32)
    assert cast_precision(base, "fp32").dtype == torch.float32
    assert cast_precision(base, "bf16").dtype == torch.bfloat16
    fp8_cast = cast_precision(base, "fp8_sim", use_ste=False)
    assert fp8_cast.dtype == torch.float32
    assert torch.isfinite(fp8_cast).all()
    with pytest.raises(ValueError):
        cast_precision(base, "int4")


@pytest.mark.parametrize("precision", ("fp32", "bf16", "fp8_sim"))
def test_smoke_forward_and_generate_across_precisions(precision: str) -> None:
    torch.manual_seed(7)
    cfg = WreathConfig.reflection_crt(
        d_model=64,
        n_heads=4,
        n_wreath_heads=2,
        vocab_size=32,
        precision=precision,
        use_chunk_parallel_scan=False,
    )
    model = Hybrid3to1WreathLM(cfg)
    model.eval()

    x = torch.randint(1, 32, (2, 10), dtype=torch.long)
    out_with_probes = model.forward(x, tracker_enabled=True, return_probes=True)
    out_no_probes = model.forward(x, tracker_enabled=True, return_probes=False)
    assert out_with_probes["logits"].shape == (2, 10, 32)
    assert torch.isfinite(out_with_probes["logits"].float()).all()
    assert torch.isfinite(out_with_probes["reg_loss"].float()).all()
    assert out_with_probes["probes"] is not None
    assert set(out_with_probes["probes"].keys()) == {"a", "b", "c", "t"}
    assert out_no_probes["probes"] is None

    # 1D tensor, 2D right-padded tensor, and list[list[int]]
    gen_1d = model.generate_greedy(torch.tensor([1, 2, 3, 4]), max_new_tokens=4)
    gen_2d = model.generate_greedy(
        torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]), max_new_tokens=4
    )
    gen_list = model.generate_greedy([[1, 2, 3], [4, 5, 6, 7]], max_new_tokens=4)
    assert gen_1d.shape == (4,)
    assert gen_2d.shape == (2, 4)
    assert gen_list.shape == (2, 4)
    assert torch.equal(gen_2d, gen_list)


@pytest.mark.parametrize(
    "variant",
    ("reflection_crt_fp32", "reflection_crt_bf16", "reflection_crt_fp8_sim"),
)
def test_gradient_flow_exp11_exact_parameter_partition(variant: str) -> None:
    torch.manual_seed(11)
    tok = OpLevelTokenizer()
    cfg = exp11.build_variant_config(variant)
    model = Hybrid3to1WreathLM(cfg)
    items = build_state_tracking_dataset(2, n_ops=4, seed=1101, tokenizer=tok)

    _assert_grad_partition(
        model,
        items,
        pad_id=tok.pad_token_id,
        return_probes=True,
        expected_total=76,
        expected_active=61,
        expected_none=set(_LIN2_UNUSED_NONE_SUFFIXES),
        expected_zero=set(_LIN2_UNUSED_ZERO_NAMES),
    )

    if variant == "reflection_crt_fp32":
        probe_names = {
            f"probe_{comp}.{wb}"
            for comp in ("a", "b", "c", "t")
            for wb in ("weight", "bias")
        }
        _assert_grad_partition(
            model,
            items,
            pad_id=tok.pad_token_id,
            return_probes=False,
            expected_total=76,
            expected_active=53,
            expected_none=set(_LIN2_UNUSED_NONE_SUFFIXES) | probe_names,
            expected_zero=set(_LIN2_UNUSED_ZERO_NAMES),
        )


def test_gradient_flow_exp12_unified_exact_parameter_partition() -> None:
    torch.manual_seed(12)
    tok = UnifiedTokenizer.load("checkpoints/exp12_tokenizers/superbpe_op_atomic")
    cfg = exp12.build_variant_config("unified_wreath_mixed_superbpe_op_atomic", tok)
    model = Hybrid3to1WreathLM(cfg)
    items = build_state_tracking_dataset(2, n_ops=4, seed=1201, tokenizer=tok)

    _assert_grad_partition(
        model,
        items,
        pad_id=tok.pad_token_id,
        return_probes=True,
        expected_total=83,
        expected_active=68,
        expected_none=set(_LIN2_UNUSED_NONE_SUFFIXES),
        expected_zero=set(_LIN2_UNUSED_ZERO_NAMES),
    )


def test_gradient_flow_exp10_configs_exact_partitions() -> None:
    torch.manual_seed(10)
    tok = OpLevelTokenizer()
    items = build_state_tracking_dataset(2, n_ops=4, seed=1001, tokenizer=tok)
    specs = {s.name: s for s in exp10.build_variant_specs()}

    expected = {
        "A1_deltanet_inter": (52, 52, set()),
        "A2_exp9d_baseline": (66, 66, set()),
        "B3_add_hb_clk_alpha": (
            66,
            62,
            {
                "lin1.wreath_clk_gate",
                "lin1.wreath_swap_gate",
                "lin2.wreath_clk_gate",
                "lin2.wreath_swap_gate",
            },
        ),
        "B6_reflection_crt_full": (
            64,
            62,
            {"lin2.wreath_clk_gate", "lin2.wreath_swap_gate"},
        ),
    }

    for name, (total_n, active_n, none_set) in expected.items():
        sp = specs[name]
        cfg = WreathConfig(wreath_mode=sp.base_mode, **sp.overrides)
        model = Hybrid3to1WreathLM(cfg)
        _assert_grad_partition(
            model,
            items,
            pad_id=tok.pad_token_id,
            return_probes=True,
            expected_total=total_n,
            expected_active=active_n,
            expected_none=none_set,
            expected_zero=set(),
        )

    # Also verify WreathConfig.reflection_crt() preset directly
    preset_model = Hybrid3to1WreathLM(WreathConfig.reflection_crt())
    _assert_grad_partition(
        preset_model,
        items,
        pad_id=tok.pad_token_id,
        return_probes=True,
        expected_total=64,
        expected_active=62,
        expected_none={"lin2.wreath_clk_gate", "lin2.wreath_swap_gate"},
        expected_zero=set(),
    )
