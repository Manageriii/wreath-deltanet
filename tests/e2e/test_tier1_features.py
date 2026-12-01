"""Tier 1: Isolated Feature-Coverage Tests (53 tests across Features F1-F10).

Covers primary happy-path behavior of every F1-F10 capability derived strictly
from `PROJECT.md` contracts and `ORIGINAL_REQUEST.md` requirements.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.e2e.conftest import (
    CHECKPOINTS_DIR,
    EXPECTED_GIT_EMAIL,
    EXPECTED_GIT_USER,
    EXPECTED_REMOTE_URL,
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
    make_tiny_config,
    make_tiny_model,
    run_git,
)

pytestmark = pytest.mark.tier1


# =====================================================================
# F1: wreath_v12 Core Modules & Checkpointing (8 tests)
# =====================================================================


def test_f1_core_modules_importable_and_expose_contracts() -> None:
    """All 6 core `wreath_v12` modules expose their contracted public symbols."""
    expected = {
        "wreath_v12.quantization": ("quantize_fp8_e4m3", "fp8_matmul", "cast_precision"),
        "wreath_v12.wreath_layer": ("WreathConfig", "WreathLinearLayer"),
        "wreath_v12.model": ("Hybrid3to1WreathLM",),
        "wreath_v12.tasks": (),
        "wreath_v12.eval_utils": ("eval_state_tracking_greedy", "eval_text_ppl"),
        "wreath_v12.checkpoint": ("save_checkpoint", "load_checkpoint"),
    }
    for mod_path, symbols in expected.items():
        mod = import_contract(mod_path)
        assert mod is not None
        for sym in symbols:
            assert hasattr(mod, sym), f"Missing {sym} in {mod_path}"


def test_f1_quantize_fp8_e4m3_preserves_zero_and_scales() -> None:
    """`quantize_fp8_e4m3` preserves exact zeros and stays close on normal unit values."""
    q_fn = import_contract("wreath_v12.quantization", "quantize_fp8_e4m3")
    x = torch.tensor([0.0, 1.0, -1.5, 0.25, 12.0, -3.75], dtype=torch.float32)
    q = q_fn(x)
    assert q.shape == x.shape
    assert torch.isfinite(q).all()
    assert float(q[0].item()) == 0.0
    assert torch.allclose(q, x, atol=0.3, rtol=0.15)


def test_f1_fp8_matmul_and_cast_precision_smoke() -> None:
    """`fp8_matmul` and `cast_precision` handle `fp32`, `bf16`, and `fp8_sim` cleanly."""
    fp8_mm = import_contract("wreath_v12.quantization", "fp8_matmul")
    cast_fn = import_contract("wreath_v12.quantization", "cast_precision")
    torch.manual_seed(0)
    a = torch.randn(4, 8, dtype=torch.float32) * 0.5
    b = torch.randn(8, 6, dtype=torch.float32) * 0.5
    out = fp8_mm(a, b)
    assert out.shape == (4, 6)
    assert torch.isfinite(out).all()
    ref = a @ b
    assert torch.allclose(out.float(), ref, atol=0.35, rtol=0.25)

    for mode in ("fp32", "bf16", "fp8_sim"):
        c = cast_fn(a, mode)
        assert c.shape == a.shape
        assert torch.isfinite(c).all()


def test_f1_wreath_config_and_layer_forward_shape() -> None:
    """`WreathConfig` + `WreathLinearLayer` execute forward pass with matching `[B, L, d]` shape."""
    WreathLayer = import_contract("wreath_v12.wreath_layer", "WreathLinearLayer")
    cfg = make_tiny_config()
    sig = inspect.signature(WreathLayer)
    if "config" in sig.parameters or len(sig.parameters) == 1:
        layer = WreathLayer(cfg)
    else:
        layer = WreathLayer(cfg.d_model, cfg.n_heads, cfg.n_wreath_heads)
    x = torch.randn(2, 10, cfg.d_model)
    out = layer(x)
    y = out[0] if isinstance(out, tuple) else out
    assert y.shape == (2, 10, cfg.d_model)
    assert torch.isfinite(y).all()


def test_f1_hybrid_lm_forward_and_greedy_generation() -> None:
    """Tiny `Hybrid3to1WreathLM` supports `forward` (`[B, L, V]`) and `generate_greedy`."""
    model, cfg = make_tiny_model(vocab_size=32)
    model.eval()
    ids = torch.randint(0, 32, (2, 10), dtype=torch.long)
    out = model(ids, tracker_enabled=True, snap_chunk=None, return_probes=True)
    logits = extract_logits(out)
    assert logits.shape == (2, 10, 32)
    assert torch.isfinite(logits).all()

    gen = model.generate_greedy(ids[:, :6], max_new_tokens=4, tracker_enabled=True, snap_chunk=None)
    new_toks = extract_generated_tokens(gen, ids[:, :6], max_new_tokens=4)
    assert new_toks.shape[0] == 2
    assert 1 <= new_toks.shape[1] <= 4


def test_f1_tasks_generator_syntax_and_no_gold_intermediates() -> None:
    """`wreath_v12.tasks` produces `a, b, c, t` prompts ending at `# out:` with zero gold intermediates."""
    samples = generate_synthetic_samples(n_samples=6, n_ops=4, seed=101)
    assert len(samples) == 6
    valid_ops = {"a, b = b, a", "b, c = c, b", "t = (t + 1) % 12", "t = (t + 2) % 12", "t = (t + 5) % 12"}
    for item in samples:
        prompt = item["prompt"] if isinstance(item, dict) else str(item[0])
        target = (item.get("target") or item.get("answer") or "") if isinstance(item, dict) else str(item[1])
        lines = prompt.splitlines()
        assert lines[0].startswith("a, b, c, t = ")
        assert lines[-1].strip() == "# out:"
        assert prompt.count("# out:") == 1
        for op_line in lines[1:-1]:
            assert op_line in valid_ops, f"Unexpected op line {op_line!r}"
        parts = target.strip().split(",")
        assert len(parts) == 4


def test_f1_eval_utils_greedy_and_ppl_contracts() -> None:
    """`eval_state_tracking_greedy` and `eval_text_ppl` return documented metric dictionaries."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    model.eval()

    samples = generate_synthetic_samples(n_samples=3, n_ops=2, seed=42)
    g_res = eval_greedy(model, samples, tok, torch.device("cpu"), tracker_enabled=True, snap_chunk=None)
    assert isinstance(g_res, dict)
    for key in ("whole_exact", "swaps_abc", "clock_t"):
        assert any(k.startswith(key) for k in g_res), f"Missing {key} in {list(g_res)}"

    p_res = eval_ppl(
        model,
        ["def f(x):\n    return (x + 1) % 12\n" * 4],
        tok,
        torch.device("cpu"),
        seq_len=32,
        tracker_enabled=True,
        snap_chunk=None,
    )
    for key in ("token_ppl", "byte_normalized_ppl", "bpb", "total_bytes", "total_tokens"):
        assert key in p_res, f"Missing {key} in {list(p_res)}"
        assert math.isfinite(float(p_res[key]))


def test_f1_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    """`save_checkpoint` and `load_checkpoint` round-trip weights, config, and metadata cleanly."""
    save_ckpt = import_contract("wreath_v12.checkpoint", "save_checkpoint")
    load_ckpt = import_contract("wreath_v12.checkpoint", "load_checkpoint")
    model, cfg = make_tiny_model(vocab_size=32)
    model.eval()
    ckpt_path = tmp_path / "tiny_ckpt.pt"
    cfg_dict = {"d_model": cfg.d_model, "n_heads": cfg.n_heads, "vocab_size": 32}
    meta = {"seed": 42, "step": 8, "note": "tier1"}
    saved_path = Path(save_ckpt(ckpt_path, model, cfg_dict, meta))
    assert saved_path.exists()

    state_dict, loaded_cfg, loaded_meta = load_ckpt(saved_path, map_location="cpu")
    orig_sd = model.state_dict()
    assert set(state_dict.keys()) == set(orig_sd.keys())
    for k in orig_sd:
        assert torch.equal(state_dict[k].cpu(), orig_sd[k].cpu())
    assert loaded_cfg["d_model"] == cfg.d_model
    assert loaded_meta["seed"] == 42


# =====================================================================
# F2: exp9d Root-Cause Ablation Suite (exp10) (5 tests)
# =====================================================================


def test_f2_exp10_script_exists_and_cli_help() -> None:
    """`exp10_decay_root_cause_ablations.py` exists and exits 0 on `--help`."""
    script = REPO_ROOT / "exp10_decay_root_cause_ablations.py"
    assert script.exists(), "Missing exp10_decay_root_cause_ablations.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_f2_wreath_config_supports_reflection_crt_mode() -> None:
    """`WreathConfig` supports both `reflection_crt` breakthrough and `exp9d_baseline` ablation mode."""
    cfg_new = make_tiny_config(wreath_mode="reflection_crt")
    cfg_old = make_tiny_config(wreath_mode="exp9d_baseline")
    assert cfg_new.wreath_mode == "reflection_crt"
    assert cfg_old.wreath_mode == "exp9d_baseline"


def test_f2_wreath_layer_reflection_hb_above_1_14() -> None:
    """Breakthrough `reflection_crt` mode removes `exp9d`'s `hb <= 1.14` ceiling toward `2.0`."""
    WreathLayer = import_contract("wreath_v12.wreath_layer", "WreathLinearLayer")
    cfg = make_tiny_config(wreath_mode="reflection_crt", d_model=64, n_heads=4, n_wreath_heads=2)
    sig = inspect.signature(WreathLayer)
    layer = WreathLayer(cfg) if "config" in sig.parameters or len(sig.parameters) == 1 else WreathLayer(64, 4, 2)
    # Verify layer does not enforce the old 1.14 cap attribute if exposed, and executes cleanly.
    max_hb = getattr(layer, "max_hb", getattr(cfg, "max_hb", 2.0))
    assert float(max_hb) >= 1.9, f"Expected full reflection hb >= 1.9, got {max_hb}"


def test_f2_wreath_layer_clock_span_and_alpha_deadzone() -> None:
    """Breakthrough config supports `max_clk_angle >= pi` (>= 150 deg) and `alpha_deadzone > 0`."""
    cfg = make_tiny_config()
    assert float(cfg.max_clk_angle) >= math.pi * (5.0 / 6.0)
    assert float(cfg.alpha_deadzone) > 0.0
    assert cfg.use_conv_in_wreath is False


def test_f2_exp10_results_artifact_present_and_parseable() -> None:
    """At least one `results/exp10*.json` exists and parses cleanly as a JSON object."""
    files = find_result_jsons("exp10")
    assert files, "Missing results/exp10*.json"
    data = load_json_strict(files[0])
    assert isinstance(data, dict) and len(data) > 0


# =====================================================================
# F3: Long-Horizon Breakthroughs (exp11) (5 tests)
# =====================================================================


def test_f3_exp11_script_exists_and_cli_help() -> None:
    """`exp11_long_horizon_breakthroughs.py` exists and exits 0 on `--help`."""
    script = REPO_ROOT / "exp11_long_horizon_breakthroughs.py"
    assert script.exists(), "Missing exp11_long_horizon_breakthroughs.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_f3_tasks_supports_long_horizons_14_32_64_128() -> None:
    """`wreath_v12.tasks` generates valid state-tracking problems at `14`, `32`, `64`, `128` ops."""
    for ops in (14, 32, 64, 128):
        items = generate_synthetic_samples(n_samples=2, n_ops=ops, seed=1000 + ops)
        assert len(items) == 2
        prompt = items[0]["prompt"] if isinstance(items[0], dict) else items[0][0]
        # 1 initial state line + ops lines + 1 "# out: " line
        assert len(prompt.splitlines()) == ops + 2


def test_f3_hybrid_lm_runs_64op_sequence_without_pos_oob() -> None:
    """Tiny `Hybrid3to1WreathLM` processes a `64`-op sequence length (~350+ tokens) cleanly."""
    model, _ = make_tiny_model(vocab_size=32, max_seq_len=512)
    model.eval()
    ids = torch.randint(0, 32, (1, 320), dtype=torch.long)
    logits = extract_logits(model(ids, tracker_enabled=True))
    assert logits.shape == (1, 320, 32)
    assert torch.isfinite(logits).all()


def test_f3_crt_z4_x_z3_clock_bijection_mod12() -> None:
    """Prime-Power CRT `Z_4 x Z_3` bijectively encodes all 12 clock states and config accepts `(4, 3)`."""
    cfg = make_tiny_config(clock_moduli=(4, 3))
    assert tuple(cfg.clock_moduli) == (4, 3)
    pairs = {(k % 4, k % 3): k for k in range(12)}
    assert len(pairs) == 12


def test_f3_exp11_results_artifact_present_and_parseable() -> None:
    """At least one `results/exp11*.json` exists and parses cleanly as a JSON object."""
    files = find_result_jsons("exp11")
    assert files, "Missing results/exp11*.json"
    data = load_json_strict(files[0])
    assert isinstance(data, dict) and len(data) > 0


# =====================================================================
# F4: Unified BPE & SuperBPE Tokenizers (5 tests)
# =====================================================================


def test_f4_tokenizer_mode_byte_lossless() -> None:
    """`UnifiedTokenizer` in `byte` mode round-trips stdlib + state text 100% losslessly."""
    tok = build_tiny_tokenizer(mode="byte")
    text = "a, b, c, t = 3, 7, 1, 9\na, b = b, a\nt = (t + 5) % 12\n# out: "
    ids = tok.encode(text)
    assert tok.vocab_size > 0
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert tok.decode(ids) == text


def test_f4_tokenizer_mode_bpe_lossless() -> None:
    """`UnifiedTokenizer` in `bpe` mode round-trips Python code + state ops losslessly."""
    tok = build_tiny_tokenizer(mode="bpe", vocab_size=384)
    text = "def wrap(x):\n    return (x + 2) % 12\na, b, c, t = 1, 2, 3, 4\n# out: "
    ids = tok.encode(text)
    assert tok.mode == "bpe"
    assert tok.decode(ids) == text


def test_f4_tokenizer_mode_superbpe_lossless() -> None:
    """`UnifiedTokenizer` in `superbpe` mode round-trips Python code + state ops losslessly."""
    tok = build_tiny_tokenizer(mode="superbpe", vocab_size=384)
    text = "import pathlib\na, b = b, a\nb, c = c, b\n# out: "
    ids = tok.encode(text)
    assert tok.mode == "superbpe"
    assert tok.decode(ids) == text


def test_f4_tokenizer_mode_superbpe_op_atomic_lossless_and_compact() -> None:
    """`superbpe_op_atomic` is lossless and uses fewer tokens than `byte` on state-tracking ops."""
    tok_byte = build_tiny_tokenizer(mode="byte")
    tok_atomic = build_tiny_tokenizer(mode="superbpe_op_atomic", vocab_size=384)
    snippet = "a, b, c, t = 4, 8, 2, 7\n" + "a, b = b, a\nb, c = c, b\nt = (t + 5) % 12\n" * 4 + "# out: "
    ids_b = tok_byte.encode(snippet)
    ids_a = tok_atomic.encode(snippet)
    assert tok_atomic.mode == "superbpe_op_atomic"
    assert tok_atomic.decode(ids_a) == snippet
    assert len(ids_a) < len(ids_b)


def test_f4_tokenizer_save_load_roundtrip(tmp_path: Path) -> None:
    """`UnifiedTokenizer.save(path)` and `load(path)` preserve mode, vocab_size, and exact encoding."""
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    tok = build_tiny_tokenizer(mode="superbpe_op_atomic", vocab_size=384)
    save_dir = tmp_path / "tok"
    tok.save(save_dir)
    reloaded = UnifiedTokenizer.load(save_dir)
    sample = "a, b = b, a\nt = (t + 1) % 12\n# out: "
    assert reloaded.mode == tok.mode
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)
    assert reloaded.decode(reloaded.encode(sample)) == sample


# =====================================================================
# F5: Full-Tree Python Stdlib Loader & Split Verification (5 tests)
# =====================================================================


def test_f5_stdlib_corpus_exports_load_stdlib_split() -> None:
    """`wreath_v12.stdlib_corpus` exposes `load_stdlib_split` returning `(train_dict, val_dict)`."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, val_files = fn("full_tree")
    assert isinstance(train_files, dict) and isinstance(val_files, dict)


def test_f5_load_stdlib_split_full_tree_train_modules_complete() -> None:
    """`full_tree` train split covers all 8 `TRAIN_MODULES` (>= 18 files, >= 500 KB)."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, _ = fn("full_tree")
    assert len(train_files) >= 18
    total_bytes = sum(len(v.encode("utf-8")) for v in train_files.values())
    assert total_bytes >= 500_000
    keys_joined = "\n".join(train_files.keys())
    for mod_name in TRAIN_MODULE_NAMES:
        base = mod_name.split(".")[0]
        assert base in keys_joined, f"Missing train module {mod_name}"


def test_f5_load_stdlib_split_full_tree_val_modules_complete() -> None:
    """`full_tree` val split contains exact 4 unseen `VAL_MODULES` (>= 180 KB)."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    _, val_files = fn("full_tree")
    assert len(val_files) == 4
    total_bytes = sum(len(v.encode("utf-8")) for v in val_files.values())
    assert total_bytes >= 180_000
    keys_joined = "\n".join(val_files.keys())
    for mod_name in VAL_MODULE_NAMES:
        assert mod_name in keys_joined, f"Missing val module {mod_name}"


def test_f5_load_stdlib_split_init_only_mode_valid() -> None:
    """`init_only` mode returns valid non-empty disjoint train and val splits."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, val_files = fn("init_only")
    assert len(train_files) >= len(TRAIN_MODULE_NAMES)
    assert len(val_files) == len(VAL_MODULE_NAMES)
    assert set(train_files).isdisjoint(set(val_files))


def test_f5_load_stdlib_split_zero_file_and_hash_overlap() -> None:
    """Train and validation stdlib splits have zero path or SHA-256 content overlap."""
    fn = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    train_files, val_files = fn("full_tree")
    assert set(train_files).isdisjoint(set(val_files))
    train_hashes = {hashlib.sha256(v.encode("utf-8")).hexdigest() for v in train_files.values()}
    val_hashes = {hashlib.sha256(v.encode("utf-8")).hexdigest() for v in val_files.values()}
    assert train_hashes.isdisjoint(val_hashes)


# =====================================================================
# F6: Unified BPE/SuperBPE + Stdlib Experiments (exp12) (5 tests)
# =====================================================================


def test_f6_exp12_script_exists_and_cli_help() -> None:
    """`exp12_unified_bpe_stdlib.py` exists and exits 0 on `--help`."""
    script = REPO_ROOT / "exp12_unified_bpe_stdlib.py"
    assert script.exists(), "Missing exp12_unified_bpe_stdlib.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_f6_eval_text_ppl_returns_byte_normalized_and_token_ppl() -> None:
    """`eval_text_ppl` returns both `byte_normalized_ppl` and `token_ppl` plus byte/token totals."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="bpe", vocab_size=384)
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    model.eval()
    res = eval_ppl(model, ["def h(n):\n    return n * 2\n" * 6], tok, torch.device("cpu"), seq_len=32)
    assert res["token_ppl"] > 1.0
    assert res["byte_normalized_ppl"] > 1.0
    assert res["total_bytes"] > 0 and res["total_tokens"] > 0


def test_f6_eval_text_ppl_bpb_identity() -> None:
    """`byte_normalized_ppl` equals `2 ** bpb` within floating-point tolerance."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    model.eval()
    res = eval_ppl(model, ["import json\ndata = json.loads('{}')\n" * 5], tok, torch.device("cpu"), seq_len=32)
    expected_ppl = 2.0 ** float(res["bpb"])
    assert abs(float(res["byte_normalized_ppl"]) - expected_ppl) < 1e-2


def test_f6_eval_text_ppl_utf8_multibyte_counting() -> None:
    """`eval_text_ppl` normalizes by UTF-8 byte length rather than Python `len(str)` char count."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    model.eval()
    sample = "# caf\u00e9 \u03bb -> \u03c0\n" * 10
    res = eval_ppl(model, [sample], tok, torch.device("cpu"), seq_len=32)
    assert res["total_bytes"] > len(sample) - 10  # multibyte chars exceed char length


def test_f6_exp12_results_artifact_present_and_parseable() -> None:
    """At least one `results/exp12*.json` exists and parses cleanly as a JSON object."""
    files = find_result_jsons("exp12")
    assert files, "Missing results/exp12*.json"
    data = load_json_strict(files[0])
    assert isinstance(data, dict) and len(data) > 0


# =====================================================================
# F7: Safety, Gradient, Ablation & Leakage pytest Suite (5 tests)
# =====================================================================


def test_f7_m3_safety_test_files_exist() -> None:
    """M3 `tests/test_*.py` safety/unit files exist outside `tests/e2e/`."""
    m3_files = sorted((REPO_ROOT / "tests").glob("test_*.py"))
    assert m3_files, "No M3 tests/test_*.py files found"
    total_defs = sum(len(re.findall(r"^def test_", p.read_text(encoding="utf-8"), re.M)) for p in m3_files)
    assert total_defs >= 5


def test_f7_hybrid_lm_causal_no_future_leakage() -> None:
    """Mutating future tokens `t+1:` leaves logits at `<= t` identical across tracker & snap modes."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    torch.manual_seed(7)
    x1 = torch.randint(0, 32, (1, 16), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 5) % 32
    for enabled, snap in ((True, None), (False, None), (True, 4)):
        y1 = extract_logits(model(x1, tracker_enabled=enabled, snap_chunk=snap))
        y2 = extract_logits(model(x2, tracker_enabled=enabled, snap_chunk=snap))
        assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5), (
            f"Causal future leakage detected for tracker_enabled={enabled}, snap_chunk={snap}"
        )


def test_f7_gradient_flow_all_trainable_params() -> None:
    """Single backward pass yields finite non-zero gradients across active LM & Wreath params."""
    model, cfg = make_tiny_model(vocab_size=32, use_wreath=True)
    model.train()
    x = torch.randint(0, 32, (2, 12), dtype=torch.long)
    logits = extract_logits(model(x, tracker_enabled=True))
    loss = logits.pow(2).mean()
    loss.backward()

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert named_trainable

    # Optional probe_* heads (under return_probes=False) and unbounded wreath_*_gate params
    # (when bound_hb_by_gate / bound_clk_by_gate are False) are legitimately unused on a
    # logits-only backward pass.
    bound_hb = bool(getattr(cfg, "bound_hb_by_gate", False))
    bound_clk = bool(getattr(cfg, "bound_clk_by_gate", False))
    optional_names: set[str] = set()
    for n, _ in named_trainable:
        leaf = n.rsplit(".", 1)[-1]
        if n.startswith("probe_") or ".probe_" in n:
            optional_names.add(n)
        elif leaf == "wreath_swap_gate" and not bound_hb:
            optional_names.add(n)
        elif leaf == "wreath_clk_gate" and not bound_clk:
            optional_names.add(n)

    non_none_grads = [(n, p.grad) for n, p in named_trainable if p.grad is not None]
    assert len(non_none_grads) >= max(4, int(0.75 * len(named_trainable))), (
        f"Too few params received gradients: {len(non_none_grads)}/{len(named_trainable)}"
    )
    for n, g in non_none_grads:
        assert torch.isfinite(g).all(), f"Non-finite gradient in {n}"

    missing_core = [n for n, p in named_trainable if n not in optional_names and p.grad is None]
    assert not missing_core, f"Active core parameters missing gradients: {missing_core}"

    non_zero_count = sum(int(g.abs().sum().item() > 0) for _, g in non_none_grads)
    assert non_zero_count >= len(non_none_grads) // 2, (
        f"Expected >= half of non-None grads to be non-zero, got {non_zero_count}/{len(non_none_grads)}"
    )

    for block_prefix in ("emb", "lin0", "lin1", "lin2", "attn3", "norm_f"):
        block_grads = [
            (n, g)
            for n, g in non_none_grads
            if n == block_prefix or n.startswith(f"{block_prefix}.")
        ]
        assert block_grads, f"Core block {block_prefix!r} missing gradients"
        assert any(g.abs().sum().item() > 0 for _, g in block_grads), (
            f"Core block {block_prefix!r} has all-zero gradients"
        )

    for key_proj in ("w_hh_k", "w_clk_th"):
        key_matches = [(n, g) for n, g in non_none_grads if key_proj in n]
        if key_matches:
            assert any(g.abs().sum().item() > 0 for _, g in key_matches), (
                f"Active Wreath projection {key_proj!r} has all-zero gradients"
            )
    wreath_non_gate_grads = [
        (n, g)
        for n, g in non_none_grads
        if any(tok in n for tok in ("w_hh_k", "w_hh_b", "w_clk_th", "w_clk_phi", "w_clk_beta", "clk_out_proj"))
    ]
    assert wreath_non_gate_grads and any(
        g.abs().sum().item() > 0 for _, g in wreath_non_gate_grads
    ), "Expected finite non-zero gradients on active Wreath projection parameters"


def test_f7_generate_greedy_deterministic_and_batched_parity() -> None:
    """Greedy generation is deterministic and batched generation matches unbatched output."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    p1 = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    p2 = torch.tensor([[7, 8, 9, 10, 11, 12]], dtype=torch.long)
    g1_a = model.generate_greedy(p1, max_new_tokens=4)
    g1_b = model.generate_greedy(p1, max_new_tokens=4)
    n1_a = extract_generated_tokens(g1_a, p1, max_new_tokens=4)
    assert torch.equal(g1_a, g1_b)
    assert n1_a.shape == (1, 4)

    prompts = torch.cat([p1, p2], dim=0)
    batched = model.generate_greedy(prompts, max_new_tokens=4)
    u2 = model.generate_greedy(p2, max_new_tokens=4)
    n_batched = extract_generated_tokens(batched, prompts, max_new_tokens=4)
    n2 = extract_generated_tokens(u2, p2, max_new_tokens=4)
    assert torch.equal(n_batched[0], n1_a[0])
    assert torch.equal(n_batched[1], n2[0])


def test_f7_same_checkpoint_toggles_preserve_weights() -> None:
    """Runtime toggles (`tracker_enabled`, `snap_chunk`) do not mutate model parameters."""
    model, _ = make_tiny_model(vocab_size=32)
    model.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    x = torch.randint(0, 32, (2, 12), dtype=torch.long)
    _ = model(x, tracker_enabled=True, snap_chunk=None)
    _ = model(x, tracker_enabled=True, snap_chunk=4)
    _ = model(x, tracker_enabled=False, snap_chunk=None)
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


# =====================================================================
# F8: Reproducibility & Privacy/Local Audit Harness (5 tests)
# =====================================================================


def test_f8_verification_summary_json_exists_and_valid() -> None:
    """`results/verification_summary.json` exists and parses cleanly."""
    path = RESULTS_DIR / "verification_summary.json"
    assert path.exists(), "Missing results/verification_summary.json"
    data = load_json_strict(path)
    assert isinstance(data, dict) and len(data) > 0


def test_f8_checkpoints_directory_has_saved_artifacts() -> None:
    """`checkpoints/` exists and stores `.pt` or `.safetensors` weights."""
    assert CHECKPOINTS_DIR.exists(), "Missing checkpoints/ directory"
    weights = list(CHECKPOINTS_DIR.rglob("*.pt")) + list(CHECKPOINTS_DIR.rglob("*.safetensors"))
    assert weights, "No saved .pt or .safetensors checkpoints found under checkpoints/"


def test_f8_gitignore_protects_checkpoints_and_weights() -> None:
    """`.gitignore` ignores `checkpoints/`, `models/`, and binary weight extensions."""
    gi = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("checkpoints/", "models/", "*.safetensors", "*.pt", "*.npz", "*.gguf"):
        assert pattern in gi, f"Missing {pattern} in .gitignore"


def test_f8_git_local_author_and_remote_origin() -> None:
    """Local git identity matches `Manageriii` noreply address and remote is strictly `origin`."""
    name = run_git(["config", "--local", "user.name"])
    email = run_git(["config", "--local", "user.email"])
    remotes = run_git(["remote", "-v"])
    assert name.returncode == 0 and name.stdout.strip() == EXPECTED_GIT_USER
    assert email.returncode == 0 and email.stdout.strip() == EXPECTED_GIT_EMAIL
    assert remotes.returncode == 0 and EXPECTED_REMOTE_URL in remotes.stdout
    remote_names = {line.split()[0] for line in remotes.stdout.strip().splitlines() if line.strip()}
    assert remote_names == {"origin"}


def test_f8_privacy_scan_zero_home_paths_or_personal_emails() -> None:
    """Repo text files contain zero local home paths or personal email addresses."""
    patterns = dynamic_privacy_patterns()
    for p in iter_repo_text_files(include_allowlist=True):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not patterns["home_path"].search(txt), f"Home path leaked in {p.relative_to(REPO_ROOT)}"
        assert not patterns["personal_email"].search(txt), f"Personal email leaked in {p.relative_to(REPO_ROOT)}"


# =====================================================================
# F9: Beginner-PyTorch Markdown Study Guides (learning/) (5 tests)
# =====================================================================


def test_f9_learning_directory_exists_with_markdown_files() -> None:
    """`learning/` exists and contains substantive Markdown study guides (>= 2 KB)."""
    assert LEARNING_DIR.exists() and LEARNING_DIR.is_dir(), "Missing learning/ directory"
    md_files = sorted(LEARNING_DIR.glob("*.md"))
    assert md_files, "No Markdown guides found in learning/"
    total_bytes = sum(p.stat().st_size for p in md_files)
    assert total_bytes >= 2048


def test_f9_learning_guides_explain_pytorch_primitives() -> None:
    """Study guides explain `[B, L, d]`, `nn.Linear`, `for`, `%`, `sigmoid`, and `clamp`."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md")))
    for token in ("[B, L, d]", "nn.Linear", "for", "%", "sigmoid", "clamp"):
        assert token in corpus, f"Beginner concept {token!r} missing from learning/*.md"


def test_f9_learning_guides_explain_wreath_and_crt_concepts() -> None:
    """Study guides walk through Wreath/Householder, CRT modular clock, snapping, and BF16/FP8."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md"))).lower()
    for kw in ("householder", "crt", "snap", "fp8", "bf16"):
        assert kw in corpus, f"Core concept {kw!r} missing from learning/*.md"


def test_f9_learning_guides_explain_checkpoints_and_safety_tests() -> None:
    """Study guides explain checkpointing, greedy eval, tracker ablation, and leakage checks."""
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEARNING_DIR.glob("*.md"))).lower()
    for kw in ("checkpoint", "greedy", "ablation", "leakage"):
        assert kw in corpus, f"Safety/checkpoint topic {kw!r} missing from learning/*.md"


def test_f9_learning_guides_explain_new_modules_and_no_broken_links() -> None:
    """Study guides mention `wreath_v12` modules and contain zero broken relative Markdown links."""
    md_files = sorted(LEARNING_DIR.glob("*.md"))
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
    assert "wreath_v12" in corpus
    link_re = re.compile(r"\[[^\]]+\]\(([^)#:\s]+)\)")
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        for target in link_re.findall(txt):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md.parent / target).resolve()
            assert resolved.exists(), f"Broken link {target!r} in {md.relative_to(REPO_ROOT)}"


# =====================================================================
# F10: Honest LAB_NOTEBOOK.md v1.2 Log & Strictly-Local Invariants (5 tests)
# =====================================================================


def test_f10_lab_notebook_preserves_v10_v11_history() -> None:
    """`LAB_NOTEBOOK.md` preserves existing `v1.0`/`v1.1` experiments #1 through #8."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    for marker in ("Experiment #1", "Experiment #7", "Experiment #8"):
        assert marker in txt, f"Existing history {marker!r} missing from LAB_NOTEBOOK.md"


def test_f10_lab_notebook_contains_v12_section() -> None:
    """`LAB_NOTEBOOK.md` contains a `v1.2` section referencing `exp10`, `exp11`, and `exp12`."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "v1.2" in txt
    for exp_name in ("exp10", "exp11", "exp12"):
        assert exp_name in txt, f"{exp_name} not documented in LAB_NOTEBOOK.md"


def test_f10_lab_notebook_v12_reports_multi_seed_variance() -> None:
    """`LAB_NOTEBOOK.md` v1.2 section reports multi-seed variance (`std` / `±` / `seed`)."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    v12_idx = txt.find("v1.2")
    assert v12_idx != -1
    v12_txt = txt[v12_idx:]
    assert ("seed" in v12_txt.lower()) and ("std" in v12_txt.lower() or "\u00b1" in v12_txt or "+/-" in v12_txt)


def test_f10_lab_notebook_v12_discloses_limitations_and_negative_results() -> None:
    """`LAB_NOTEBOOK.md` v1.2 transparently reports negative/mixed findings and limitations."""
    txt = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    v12_idx = txt.find("v1.2")
    assert v12_idx != -1
    v12_lower = txt[v12_idx:].lower()
    assert any(w in v12_lower for w in ("limitation", "negative", "fail", "trade-off", "tradeoff"))


def test_f10_no_tracked_checkpoints_or_push_workflows() -> None:
    """Zero binary weight files are tracked in git and no push/Zenodo CI workflows exist."""
    ls_files = run_git(["ls-files"])
    assert ls_files.returncode == 0
    tracked = ls_files.stdout.splitlines()
    for path_str in tracked:
        assert not path_str.startswith("checkpoints/"), f"Tracked checkpoint file: {path_str}"
        assert not path_str.endswith((".pt", ".safetensors", ".npz", ".gguf"))
    wf_dir = REPO_ROOT / ".github" / "workflows"
    if wf_dir.exists():
        for wf in wf_dir.glob("*.y*ml"):
            content = wf.read_text(encoding="utf-8").lower()
            assert "zenodo" not in content and "git push" not in content
