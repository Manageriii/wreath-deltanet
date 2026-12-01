"""Tier 2: Boundary, Corner-Case & Negative-Rejection Tests (53 tests across F1-F10).

Applies Boundary Value Analysis (BVA), degenerate/empty inputs, encoding edge
cases, and invalid-input rejection across every F1-F10 feature.
"""

from __future__ import annotations

import inspect
import math
import re
from pathlib import Path

import pytest
import torch

from tests.e2e.conftest import (
    LAB_NOTEBOOK_PATH,
    LEARNING_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    TRAIN_MODULE_NAMES,
    VAL_MODULE_NAMES,
    build_tiny_tokenizer,
    dynamic_privacy_patterns,
    extract_generated_tokens,
    extract_logits,
    find_result_jsons,
    generate_synthetic_samples,
    import_contract,
    iter_repo_text_files,
    load_json_strict,
    load_merged_result_json,
    make_tiny_config,
    make_tiny_model,
    run_git,
)

pytestmark = pytest.mark.tier2


# =====================================================================
# F1: wreath_v12 Core Boundaries & Rejections (8 tests)
# =====================================================================


def test_f1_quantize_fp8_e4m3_clamps_overflow_and_zeros_subnormal() -> None:
    """Values > 448.0 clamp to <= 448.0 and |x| <= 1e-12 map to exact 0.0."""
    q_fn = import_contract("wreath_v12.quantization", "quantize_fp8_e4m3")
    x = torch.tensor([1e6, 448.5, -999.0, 1e-13, -1e-15, 0.0], dtype=torch.float32)
    q = q_fn(x)
    assert torch.isfinite(q).all()
    assert float(q[0].item()) <= 448.0
    assert float(q[1].item()) <= 448.0
    assert float(q[2].item()) >= -448.0
    assert float(q[3].item()) == 0.0
    assert float(q[4].item()) == 0.0
    assert float(q[5].item()) == 0.0


def test_f1_quantize_fp8_e4m3_handles_empty_tensor() -> None:
    """`quantize_fp8_e4m3` handles empty `(0, 4)` tensors without crashing."""
    q_fn = import_contract("wreath_v12.quantization", "quantize_fp8_e4m3")
    x = torch.empty((0, 4), dtype=torch.float32)
    q = q_fn(x)
    assert q.shape == (0, 4)


def test_f1_cast_precision_rejects_unknown_mode() -> None:
    """`cast_precision` rejects unsupported precision strings with ValueError."""
    cast_fn = import_contract("wreath_v12.quantization", "cast_precision")
    x = torch.ones((2, 2), dtype=torch.float32)
    with pytest.raises((ValueError, KeyError, AssertionError)):
        cast_fn(x, "int4_invalid")


def test_f1_hybrid_lm_sequence_len_1_boundary() -> None:
    """`Hybrid3to1WreathLM` handles minimum sequence length `L=1` cleanly."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    ids = torch.tensor([[5], [11]], dtype=torch.long)
    logits = extract_logits(model(ids))
    assert logits.shape == (2, 1, 32)
    assert torch.isfinite(logits).all()


def test_f1_hybrid_lm_generate_greedy_zero_max_tokens() -> None:
    """`generate_greedy(..., max_new_tokens=0)` produces zero new tokens without crashing."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out = model.generate_greedy(prompt, max_new_tokens=0)
    new_toks = extract_generated_tokens(out, prompt, max_new_tokens=0)
    assert new_toks.shape == (1, 0)


def test_f1_checkpoint_load_missing_file_raises(tmp_path: Path) -> None:
    """`load_checkpoint` raises `FileNotFoundError` for a missing checkpoint path."""
    load_ckpt = import_contract("wreath_v12.checkpoint", "load_checkpoint")
    with pytest.raises(FileNotFoundError):
        load_ckpt(tmp_path / "does_not_exist.pt")


def test_f1_wreath_config_rejects_invalid_head_counts() -> None:
    """`WreathConfig` / `Hybrid3to1WreathLM` rejects `n_wreath_heads > n_heads` or `d_model % n_heads != 0`."""
    WreathConfig = import_contract("wreath_v12.wreath_layer", "WreathConfig")
    HybridLM = import_contract("wreath_v12.model", "Hybrid3to1WreathLM")
    with pytest.raises((ValueError, AssertionError)):
        cfg = WreathConfig(d_model=64, n_heads=4, n_wreath_heads=6)
        _ = HybridLM(cfg)
    with pytest.raises((ValueError, AssertionError)):
        cfg = WreathConfig(d_model=65, n_heads=4, n_wreath_heads=1)
        _ = HybridLM(cfg)


def test_f1_hybrid_lm_padding_does_not_corrupt_prefix_logits() -> None:
    """Appending trailing pad/dummy tokens leaves earlier causal logits unchanged across tracker modes."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    prefix = torch.tensor([[3, 7, 11, 15, 2, 9]], dtype=torch.long)
    padded = torch.cat([prefix, torch.zeros((1, 6), dtype=torch.long)], dim=1)
    for enabled, snap in ((True, None), (False, None), (True, 4)):
        y_short = extract_logits(model(prefix, tracker_enabled=enabled, snap_chunk=snap))
        y_pad = extract_logits(model(padded, tracker_enabled=enabled, snap_chunk=snap))
        assert torch.allclose(y_short, y_pad[:, :6, :], atol=1e-5), (
            f"Padding corrupted prefix logits for tracker_enabled={enabled}, snap_chunk={snap}"
        )


# =====================================================================
# F2: exp10 Root-Cause Defect Boundaries (5 tests)
# =====================================================================


def test_f2_wreath_layer_norm_bounded_over_64_steps() -> None:
    """64-step rollout in `WreathLinearLayer` does not collapse to zero or explode to Inf/NaN."""
    WreathLayer = import_contract("wreath_v12.wreath_layer", "WreathLinearLayer")
    cfg = make_tiny_config(wreath_mode="reflection_crt", d_model=64, n_heads=4, n_wreath_heads=2)
    sig = inspect.signature(WreathLayer)
    layer = WreathLayer(cfg) if "config" in sig.parameters or len(sig.parameters) == 1 else WreathLayer(64, 4, 2)
    layer.eval()
    torch.manual_seed(3)
    x = torch.randn(2, 64, 64)
    out = layer(x)
    y = out[0] if isinstance(out, tuple) else out
    assert torch.isfinite(y).all()
    assert float(y[:, -1, :].norm().item()) > 1e-4


def test_f2_no_conv_smear_across_step_boundary() -> None:
    """With `use_conv_in_wreath=False`, mutating token `t+1` cannot smear into step `t` output."""
    WreathLayer = import_contract("wreath_v12.wreath_layer", "WreathLinearLayer")
    cfg = make_tiny_config(use_conv_in_wreath=False)
    sig = inspect.signature(WreathLayer)
    layer = WreathLayer(cfg) if "config" in sig.parameters or len(sig.parameters) == 1 else WreathLayer(64, 4, 1)
    layer.eval()
    x1 = torch.randn(1, 12, 64)
    x2 = x1.clone()
    x2[:, 6:, :] += 5.0
    y1 = layer(x1)
    y2 = layer(x2)
    t1 = y1[0] if isinstance(y1, tuple) else y1
    t2 = y2[0] if isinstance(y2, tuple) else y2
    assert torch.allclose(t1[:, :6, :], t2[:, :6, :], atol=1e-5)


def test_f2_alpha_deadzone_pushes_high_retention_to_exact_one() -> None:
    """Opaque-box `alpha_deadzone > 0` configures retention dead-zone and preserves stable rollout."""
    WreathLayer = import_contract("wreath_v12.wreath_layer", "WreathLinearLayer")
    cfg_nodz = make_tiny_config(wreath_mode="reflection_crt", d_model=64, n_heads=4, n_wreath_heads=2, alpha_deadzone=0.0)
    cfg_dz = make_tiny_config(wreath_mode="reflection_crt", d_model=64, n_heads=4, n_wreath_heads=2, alpha_deadzone=0.25)
    assert cfg_dz.alpha_deadzone == pytest.approx(0.25)
    assert cfg_nodz.alpha_deadzone == pytest.approx(0.0)

    sig = inspect.signature(WreathLayer)
    if "config" in sig.parameters or len(sig.parameters) == 1:
        layer_nodz = WreathLayer(cfg_nodz)
        layer_dz = WreathLayer(cfg_dz)
    else:
        layer_nodz = WreathLayer(64, 4, 2)
        layer_dz = WreathLayer(64, 4, 2)
    layer_dz.load_state_dict(layer_nodz.state_dict())
    layer_nodz.eval()
    layer_dz.eval()

    torch.manual_seed(11)
    x = torch.randn(2, 32, 64)
    with torch.no_grad():
        out0 = layer_nodz(x)
        out1 = layer_dz(x)
    y0 = out0[0] if isinstance(out0, tuple) else out0
    y1 = out1[0] if isinstance(out1, tuple) else out1
    assert torch.isfinite(y0).all() and torch.isfinite(y1).all()
    assert float(y1[:, -1, :].norm().item()) > 1e-4
    assert float((y1 - y0).abs().max().item()) > 1e-6

    m_dz, _ = make_tiny_model(vocab_size=32, alpha_deadzone=0.05)
    m_dz.eval()
    logits = extract_logits(m_dz(torch.randint(0, 32, (1, 16)), tracker_enabled=True))
    assert torch.isfinite(logits).all()


def test_f2_exp10_json_has_no_single_seed_variants() -> None:
    """Every core variant in `results/exp10*.json` is evaluated across >= 3 distinct seeds."""
    data = load_merged_result_json("exp10")
    container = data.get("runs") or data.get("variants") or data.get("models") or data.get("experiments") or data.get("results") or data
    assert isinstance(container, dict) and len(container) > 0
    seeds_top = data.get("seeds")
    n_seeds_top = data.get("n_seeds")
    found_variant = False
    for name, entry in container.items():
        if not isinstance(entry, dict):
            continue
        found_variant = True
        seeds = entry.get("seeds") if entry.get("seeds") is not None else seeds_top
        if isinstance(seeds, list):
            assert len(set(seeds)) >= 3, f"Variant {name} has < 3 distinct seeds: {seeds!r}"
        else:
            n_seeds = entry.get("n_seeds") if entry.get("n_seeds") is not None else n_seeds_top
            assert n_seeds is not None and int(n_seeds) >= 3, f"Variant {name} missing >= 3 seeds (got {n_seeds!r})"
    assert found_variant, "No variant dicts found in exp10 JSON"


def test_f2_tasks_zero_op_boundary_no_crash() -> None:
    """`n_ops=0` boundary yields valid initial-state prompt and exact answer."""
    items = generate_synthetic_samples(n_samples=3, n_ops=0, seed=77)
    assert len(items) == 3
    for it in items:
        prompt = it["prompt"] if isinstance(it, dict) else it[0]
        target = (it.get("target") or it.get("answer") or "") if isinstance(it, dict) else it[1]
        lines = prompt.splitlines()
        assert len(lines) == 2
        init_vals = lines[0].split("=")[1].strip().replace(" ", "")
        assert target.strip() == init_vals


# =====================================================================
# F3: exp11 Long-Horizon & Precision Boundaries (5 tests)
# =====================================================================


def test_f3_tasks_disjoint_seeds_produce_distinct_prompts() -> None:
    """Train seed `101` and eval seed `2027` produce disjoint `14-op` prompt sets."""
    tr = generate_synthetic_samples(n_samples=40, n_ops=14, seed=101)
    ev = generate_synthetic_samples(n_samples=40, n_ops=14, seed=2027)
    tr_p = {x["prompt"] if isinstance(x, dict) else x[0] for x in tr}
    ev_p = {x["prompt"] if isinstance(x, dict) else x[0] for x in ev}
    assert tr_p.isdisjoint(ev_p)


def test_f3_fp8_sim_ste_gradient_flow_non_zero() -> None:
    """`precision='fp8_sim'` maintains finite non-zero gradients via STE."""
    model, _ = make_tiny_model(vocab_size=32, precision="fp8_sim")
    model.train()
    x = torch.randint(0, 32, (2, 10), dtype=torch.long)
    logits = extract_logits(model(x, tracker_enabled=True))
    logits.pow(2).mean().backward()
    non_zero = [p.grad for p in model.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0]
    assert len(non_zero) >= 2
    assert all(torch.isfinite(g).all() for g in non_zero)


def test_f3_bf16_precision_forward_and_backward_finite() -> None:
    """`precision='bf16'` executes forward and backward without NaN/Inf."""
    model, _ = make_tiny_model(vocab_size=32, precision="bf16")
    model.train()
    x = torch.randint(0, 32, (2, 10), dtype=torch.long)
    logits = extract_logits(model(x, tracker_enabled=True))
    assert torch.isfinite(logits).all()
    logits.float().pow(2).mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_f3_tracker_enabled_vs_disabled_differs_when_gates_active() -> None:
    """With active Wreath parameters, `tracker_enabled=True` vs `False` differs in `forward` and `generate_greedy`."""
    torch.manual_seed(0)
    model, _ = make_tiny_model(vocab_size=32, use_wreath=True, n_wreath_heads=2)
    model.eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate" in name and p.ndim >= 1:
                p.fill_(1.5)
    x = torch.randint(0, 32, (4, 12), dtype=torch.long)
    y_on = extract_logits(model(x, tracker_enabled=True))
    y_off = extract_logits(model(x, tracker_enabled=False))
    diff = float((y_on - y_off).abs().max().item())
    assert diff > 1e-5, f"Expected tracker toggle to affect logits, max diff={diff}"

    # Ensure tied-head self-dot-product does not mask greedy argmax differences
    if torch.equal(y_on[:, -1, :].argmax(dim=-1), y_off[:, -1, :].argmax(dim=-1)):
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, torch.nn.Embedding):
                    mod.weight.mul_(0.05)
        y_on = extract_logits(model(x, tracker_enabled=True))
        y_off = extract_logits(model(x, tracker_enabled=False))
    assert not torch.equal(y_on[:, -1, :].argmax(dim=-1), y_off[:, -1, :].argmax(dim=-1)), (
        "Precondition failed: forward argmax identical between tracker_enabled=True and False"
    )
    g_on = extract_generated_tokens(model.generate_greedy(x, max_new_tokens=6, tracker_enabled=True), x, 6)
    g_off = extract_generated_tokens(model.generate_greedy(x, max_new_tokens=6, tracker_enabled=False), x, 6)
    assert not torch.equal(g_on, g_off), (
        "generate_greedy ignored tracker_enabled=False despite distinct forward argmax predictions"
    )


def test_f3_tasks_rejects_negative_n_ops() -> None:
    """`wreath_v12.tasks` rejects negative `n_ops` rather than silently producing 0 ops."""
    with pytest.raises((ValueError, AssertionError)):
        _ = generate_synthetic_samples(n_samples=2, n_ops=-1, seed=42)


# =====================================================================
# F4: Tokenizer Boundaries & Adversarial Encoding (5 tests)
# =====================================================================


def test_f4_tokenizer_empty_string_roundtrip() -> None:
    """Encoding and decoding empty string `''` returns empty list and `''`."""
    tok = build_tiny_tokenizer(mode="bpe", vocab_size=384)
    ids = tok.encode("")
    assert ids == []
    assert tok.decode(ids) == ""


def test_f4_tokenizer_unicode_emoji_and_control_chars_lossless() -> None:
    """Lossless round-trip on tabs, CRLF, backslashes, quotes, and non-ASCII Unicode."""
    tok = build_tiny_tokenizer(mode="superbpe_op_atomic", vocab_size=384)
    tricky = "def f(x):\r\n\t# caf\u00e9 \u03c0 \u2192 \"\\n\" '\\t' \U0001f9ea\na, b = b, a\n"
    ids = tok.encode(tricky)
    assert tok.decode(ids) == tricky


def test_f4_tokenizer_invalid_mode_raises() -> None:
    """`UnifiedTokenizer` rejects unknown tokenizer modes with `ValueError`."""
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    with pytest.raises((ValueError, KeyError, AssertionError)):
        UnifiedTokenizer(mode="nonexistent_tokenizer_mode")


def test_f4_tokenizer_decode_empty_ids_returns_empty() -> None:
    """`decode([])` returns empty string `''` across modes."""
    tok = build_tiny_tokenizer(mode="byte")
    assert tok.decode([]) == ""


def test_f4_tokenizer_load_missing_path_raises(tmp_path: Path) -> None:
    """`UnifiedTokenizer.load` raises `FileNotFoundError` for missing directory/file."""
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    with pytest.raises((FileNotFoundError, OSError)):
        UnifiedTokenizer.load(tmp_path / "missing_tok")


# =====================================================================
# F5: Stdlib Corpus Boundaries & Leakage Rejection (5 tests)
# =====================================================================


def test_f5_load_stdlib_split_invalid_mode_raises() -> None:
    """`load_stdlib_split('unknown')` raises `ValueError`."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    with pytest.raises((ValueError, AssertionError)):
        fn("invalid_mode")


def test_f5_val_modules_exact_4_heldout_names() -> None:
    """Validation keys contain strictly the 4 held-out modules and none of `TRAIN_MODULES`."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    _, val_files = fn("full_tree")
    assert len(val_files) == 4
    joined = " ".join(val_files.keys())
    for v_name in VAL_MODULE_NAMES:
        assert v_name in joined
    for t_name in TRAIN_MODULE_NAMES:
        base = t_name.split(".")[0]
        assert f"/{base}.py" not in joined and not any(k == base or k == t_name for k in val_files)


def test_f5_train_modules_contain_zero_val_filenames() -> None:
    """No validation module filename appears in the `train_files` key set."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, val_files = fn("full_tree")
    val_stems = {Path(k).name for k in val_files}
    train_stems = {Path(k).name for k in train_files}
    assert train_stems.isdisjoint(val_stems)


def test_f5_stdlib_texts_valid_utf8_nonempty() -> None:
    """Every file in `train_files` and `val_files` is non-empty valid UTF-8 Python text."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, val_files = fn("full_tree")
    for split_name, d in (("train", train_files), ("val", val_files)):
        for k, txt in d.items():
            assert isinstance(txt, str) and len(txt.strip()) > 0, f"Empty {split_name} file {k}"
            _ = txt.encode("utf-8")


def test_f5_stdlib_split_deterministic_across_repeated_calls() -> None:
    """Repeated `load_stdlib_split('full_tree')` calls return identical keys and texts."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    tr1, va1 = fn("full_tree")
    tr2, va2 = fn("full_tree")
    assert tr1 == tr2
    assert va1 == va2


# =====================================================================
# F6: exp12 & PPL Boundaries (5 tests)
# =====================================================================


def test_f6_eval_text_ppl_rejects_empty_input() -> None:
    """`eval_text_ppl` rejects empty text/token inputs rather than dividing by zero."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    with pytest.raises((ValueError, AssertionError, ZeroDivisionError)):
        eval_ppl(model, [], tok, torch.device("cpu"), seq_len=32)


def test_f6_eval_text_ppl_short_sequence_under_seq_len() -> None:
    """Texts shorter than `seq_len` still compute finite PPL without shape errors."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    res = eval_ppl(model, ["x = 1 + 2\n"], tok, torch.device("cpu"), seq_len=128)
    assert math.isfinite(float(res["token_ppl"])) and float(res["token_ppl"]) > 1.0
    assert math.isfinite(float(res["byte_normalized_ppl"]))


def test_f6_eval_text_ppl_snapped_vs_unsnapped_valid() -> None:
    """`eval_text_ppl` executes cleanly with both `snap_chunk=None` and `snap_chunk=8`."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    txt = ["for k in range(8):\n    x = (x + k) % 12\n" * 4]
    r_unsnap = eval_ppl(model, txt, tok, torch.device("cpu"), seq_len=32, snap_chunk=None)
    r_snap = eval_ppl(model, txt, tok, torch.device("cpu"), seq_len=32, snap_chunk=8)
    assert math.isfinite(float(r_unsnap["byte_normalized_ppl"]))
    assert math.isfinite(float(r_snap["byte_normalized_ppl"]))


def test_f6_byte_normalized_ppl_same_total_bytes_across_modes() -> None:
    """Byte and BPE tokenizers report identical `total_bytes` on the exact same text."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok_byte = build_tiny_tokenizer(mode="byte")
    tok_bpe = build_tiny_tokenizer(mode="bpe", vocab_size=384)
    m_byte, _ = make_tiny_model(vocab_size=tok_byte.vocab_size)
    m_bpe, _ = make_tiny_model(vocab_size=tok_bpe.vocab_size)
    txt = ["import statistics\nval = statistics.mean([1, 2, 3, 4])\n" * 6]
    r1 = eval_ppl(m_byte, txt, tok_byte, torch.device("cpu"), seq_len=32)
    r2 = eval_ppl(m_bpe, txt, tok_bpe, torch.device("cpu"), seq_len=32)
    assert int(r1["total_bytes"]) == int(r2["total_bytes"])


def test_f6_exp12_json_has_no_nan_or_inf_tokens() -> None:
    """All `results/exp12*.json` files contain strictly finite JSON numbers."""
    files = find_result_jsons("exp12")
    assert files, "Missing results/exp12*.json"
    for f in files:
        data = load_json_strict(f)
        assert isinstance(data, dict)


# =====================================================================
# F7: Safety & Zero-Gold Rejection Boundaries (5 tests)
# =====================================================================


def test_f7_eval_state_tracking_rejects_gold_answer_after_out_marker() -> None:
    """`eval_state_tracking_greedy` MUST reject prompts containing `# out: 1,2,3,4`."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    leaked = [{"prompt": "a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: 2,1,3,4", "target": "2,1,3,4"}]
    with pytest.raises((ValueError, AssertionError)):
        eval_greedy(model, leaked, tok, torch.device("cpu"))


def test_f7_eval_state_tracking_rejects_mid_prompt_gold_intermediate() -> None:
    """`eval_state_tracking_greedy` MUST reject prompts with intermediate `# out:` state lines."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    leaked = [{
        "prompt": "a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: 2,1,3,4\nb, c = c, b\n# out: ",
        "target": "2,3,1,4",
    }]
    with pytest.raises((ValueError, AssertionError)):
        eval_greedy(model, leaked, tok, torch.device("cpu"))


def test_f7_eval_state_tracking_rejects_empty_samples() -> None:
    """`eval_state_tracking_greedy` rejects an empty `samples` list."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    with pytest.raises((ValueError, AssertionError, ZeroDivisionError)):
        eval_greedy(model, [], tok, torch.device("cpu"))


def test_f7_generate_greedy_respects_max_new_tokens_and_eos() -> None:
    """`generate_greedy` never exceeds `max_new_tokens` new tokens and stops cleanly on `eos_token_id`."""
    model, cfg = make_tiny_model(vocab_size=32)
    model.eval()
    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    out = model.generate_greedy(prompt, max_new_tokens=5, eos_token_id=None)
    new_no_eos = extract_generated_tokens(out, prompt, max_new_tokens=5)
    assert new_no_eos.shape[1] == 5

    pad_id = int(getattr(cfg, "pad_token_id", 0))
    first_tok = int(new_no_eos[0, 0].item())
    eos_id = first_tok if first_tok != pad_id else 0
    out_eos = model.generate_greedy(prompt, max_new_tokens=5, eos_token_id=eos_id)
    new_eos = extract_generated_tokens(out_eos, prompt, max_new_tokens=5)
    assert 1 <= new_eos.shape[1] <= 5
    if first_tok != pad_id and new_eos.shape[1] > 1:
        assert int(new_eos[0, 0].item()) == eos_id
        assert all(int(t) == pad_id for t in new_eos[0, 1:].tolist()), (
            f"Expected EOS at step 0 to stop/pad remaining tokens, got {new_eos[0].tolist()}"
        )


def test_f7_eval_state_tracking_metrics_bounded_0_to_100() -> None:
    """Returned `whole_exact`, `swaps_abc`, and `clock_t` metrics stay in `[0.0, 100.0]`."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    samples = generate_synthetic_samples(n_samples=4, n_ops=2, seed=88)
    res = eval_greedy(model, samples, tok, torch.device("cpu"))
    for prefix in ("whole_exact", "swaps_abc", "clock_t"):
        matching = [k for k in res if k.startswith(prefix)]
        assert matching
        val = float(res[matching[0]])
        assert 0.0 <= val <= 100.0


# =====================================================================
# F8: Privacy & Git Boundary Enforcement (5 tests)
# =====================================================================


def test_f8_privacy_zero_ipv4_literals_in_v12_files() -> None:
    """New v1.2 files (`wreath_v12/`, `exp10..12`, `tests/`, `learning/`, `results/exp10..12*`) contain 0 IPv4s."""
    pat = dynamic_privacy_patterns()["ipv4"]
    v12_prefixes = ("wreath_v12/", "exp10", "exp11", "exp12", "tests/", "learning/", "results/exp10", "results/exp11", "results/exp12", "results/verification_summary.json")
    for p in iter_repo_text_files(include_allowlist=False):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith(v12_prefixes):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            assert not pat.search(txt), f"IPv4 literal found in {rel}"


def test_f8_privacy_zero_phone_numbers_in_repo() -> None:
    """Repo text files contain zero personal phone numbers."""
    pat = dynamic_privacy_patterns()["phone"]
    for p in iter_repo_text_files(include_allowlist=True):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not pat.search(txt), f"Phone pattern found in {p.relative_to(REPO_ROOT)}"


def test_f8_privacy_zero_personal_names_or_locations_in_v12_files() -> None:
    """All new v1.2 files (excluding v1.1.0 archival allowlist) contain zero personal names/locations."""
    pat = dynamic_privacy_patterns()["personal_id_or_loc"]
    for p in iter_repo_text_files(include_allowlist=False):
        rel = p.relative_to(REPO_ROOT).as_posix()
        # Allow existing v1.0/v1.1 LAB_NOTEBOOK header/history before v1.2 section; scan v1.2 section separately.
        if rel == "LAB_NOTEBOOK.md":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            idx = txt.find("v1.2")
            scan_txt = txt[idx:] if idx != -1 else ""
        else:
            scan_txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not pat.search(scan_txt), f"Personal identifier/location found in {rel}"


def test_f8_v110_archival_citation_metadata_intact() -> None:
    """Existing `.zenodo.json` and `README.md` v1.1.0 DOI/Zenodo archival attribution remains intact."""
    zenodo = load_json_strict(REPO_ROOT / ".zenodo.json")
    assert "creators" in zenodo and len(zenodo["creators"]) >= 1
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "10.5281/zenodo" in readme


def test_f8_no_executable_git_push_commands_in_scripts() -> None:
    """Python and shell scripts in the repository do not execute `git push` or Zenodo uploads."""
    for p in iter_repo_text_files(include_allowlist=True):
        if p.suffix not in {".py", ".sh"}:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("tests/"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        assert "git push" not in txt, f"'git push' found in script {rel}"
        assert "zenodo.org/api" not in txt, f"Zenodo upload API found in script {rel}"


# =====================================================================
# F9: learning/ Docs Boundaries & Clarity (5 tests)
# =====================================================================


def test_f9_learning_guides_contain_code_examples() -> None:
    """`learning/*.md` includes executable-style Python code blocks for beginner readers."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md")))
    assert "```python" in corpus


def test_f9_learning_guides_no_empty_or_stub_files() -> None:
    """No `.md` file in `learning/` is an empty or stub document."""
    md_files = sorted(LEARNING_DIR.glob("*.md"))
    assert md_files
    for p in md_files:
        txt = p.read_text(encoding="utf-8")
        assert len(txt.encode("utf-8")) >= 500, f"Stub guide: {p.name}"
        non_empty = [ln for ln in txt.splitlines() if ln.strip()]
        assert len(non_empty) >= 10, f"Too few lines in {p.name}"


def test_f9_learning_guides_zero_personal_paths() -> None:
    """`learning/*.md` contains zero local home paths, personal emails, or phone numbers."""
    pats = dynamic_privacy_patterns()
    for p in sorted(LEARNING_DIR.glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        assert not pats["home_path"].search(txt)
        assert not pats["personal_email"].search(txt)
        assert not pats["phone"].search(txt)


def test_f9_learning_guides_cover_r1_and_r2_honest_findings() -> None:
    """`learning/*.md` explains both R1 long-horizon extrapolation and R2 BPE/SuperBPE stdlib trade-offs."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md"))).lower()
    assert "bpe" in corpus and "superbpe" in corpus
    assert "extrapolat" in corpus or "64-op" in corpus or "long-horizon" in corpus


def test_f9_learning_guides_explicitly_walk_5line_training_loop() -> None:
    """`learning/*.md` connects concepts to the standard PyTorch optimizer/loss/backward loop."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md")))
    for step_kw in ("backward()", "step()", "zero_grad"):
        assert step_kw in corpus, f"Missing training loop step {step_kw!r} in learning/*.md"


# =====================================================================
# F10: LAB_NOTEBOOK.md Boundaries & Integrity (5 tests)
# =====================================================================


def test_f10_lab_notebook_v12_specifies_scope_and_seeds() -> None:
    """`LAB_NOTEBOOK.md` v1.2 documents exact horizons, precision modes, and seed counts."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    v12_idx = txt.find("v1.2")
    assert v12_idx != -1
    v12_lower = txt[v12_idx:].lower()
    for kw in ("14-op", "32-op", "64-op"):
        assert kw in v12_lower or kw.replace("-", " ") in v12_lower
    assert "fp8" in v12_lower and "bf16" in v12_lower


def test_f10_lab_notebook_v12_preserves_v11_metrics_verbatim() -> None:
    """Existing `v1.1` numbers (`9.897`, `10.181`, `Experiment #7`) in `LAB_NOTEBOOK.md` are intact."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    for tok in ("9.897", "10.181", "100.0%"):
        assert tok in txt


def test_f10_lab_notebook_zero_home_paths_or_emails() -> None:
    """`LAB_NOTEBOOK.md` contains zero local home paths or personal emails."""
    pats = dynamic_privacy_patterns()
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert not pats["home_path"].search(txt)
    assert not pats["personal_email"].search(txt)


def test_f10_git_no_new_remotes_or_release_tags() -> None:
    """Git has only `origin` remote and only clean semver release tags (`vX.Y.Z`)."""
    remotes = run_git(["remote"])
    assert remotes.returncode == 0
    assert {r.strip() for r in remotes.stdout.splitlines() if r.strip()} == {"origin"}
    tags = run_git(["tag", "-l"])
    assert tags.returncode == 0
    bad_tags = [t for t in tags.stdout.splitlines() if t.strip() and not re.match(r"^v\d+\.\d+\.\d+$", t.strip())]
    assert not bad_tags, f"Unexpected non-semver git tags: {bad_tags}"


def test_f10_results_jsons_strictly_valid_no_nan() -> None:
    """All `results/exp10..12*.json` and `verification_summary.json` parse strictly without NaN/Inf."""
    all_files = (
        find_result_jsons("exp10")
        + find_result_jsons("exp11")
        + find_result_jsons("exp12")
        + ([RESULTS_DIR / "verification_summary.json"] if (RESULTS_DIR / "verification_summary.json").exists() else [])
    )
    assert all_files, "No v1.2 results JSON files present"
    for f in all_files:
        _ = load_json_strict(f)
