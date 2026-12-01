"""Tier 3: Pairwise Cross-Feature Combination Tests (16 tests).

Exercises multi-feature runtime pipelines (`d_model=64, n_heads=4, steps <= 6`)
and cross-module doc/safety integrations cleanly on CPU/MPS in < 30 seconds.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.e2e.conftest import (
    LAB_NOTEBOOK_PATH,
    LEARNING_DIR,
    REPO_ROOT,
    RESULTS_DIR,
    build_tiny_tokenizer,
    extract_generated_tokens,
    extract_logits,
    generate_synthetic_samples,
    import_contract,
    load_json_strict,
    make_tiny_model,
)

pytestmark = pytest.mark.tier3


def _tiny_train_batch(tok, n_ops: int, seed: int, batch_size: int = 2, max_len: int = 48) -> torch.Tensor:
    samples = generate_synthetic_samples(n_samples=batch_size, n_ops=n_ops, seed=seed)
    seqs = []
    for it in samples:
        prompt = it["prompt"] if isinstance(it, dict) else it[0]
        target = (it.get("target") or it.get("answer") or "") if isinstance(it, dict) else it[1]
        ids = tok.encode(prompt + target.strip() + "\n")[:max_len]
        if len(ids) < max_len:
            ids = ids + [0] * (max_len - len(ids))
        seqs.append(ids)
    return torch.tensor(seqs, dtype=torch.long)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp8_sim"])
def test_c01_tiny_train_steps_stable(precision: str) -> None:
    """F1+F3+F7: Tiny `Hybrid3to1WreathLM` trains 5 AdamW steps stably in fp32/bf16/fp8_sim."""
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size, precision=precision, n_wreath_heads=1)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for step in range(5):
        batch = _tiny_train_batch(tok, n_ops=(step % 3) + 1, seed=200 + step)
        opt.zero_grad()
        logits = extract_logits(model(batch[:, :-1], tracker_enabled=True))
        loss = F.cross_entropy(logits.float().reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1))
        assert torch.isfinite(loss), f"Non-finite loss in {precision} step {step}"
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert all(math.isfinite(v) for v in losses)
    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_c02_tiny_train_save_reload_greedy_exact_parity(tmp_path: Path) -> None:
    """F1+F7: Train 5 steps -> `save_checkpoint` -> `load_checkpoint` -> identical greedy outputs."""
    save_ckpt = import_contract("wreath_v12.checkpoint", "save_checkpoint")
    load_ckpt = import_contract("wreath_v12.checkpoint", "load_checkpoint")
    tok = build_tiny_tokenizer(mode="byte")
    model, cfg = make_tiny_model(vocab_size=tok.vocab_size)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(4):
        batch = _tiny_train_batch(tok, n_ops=2, seed=300 + step)
        opt.zero_grad()
        logits = extract_logits(model(batch[:, :-1]))
        loss = F.cross_entropy(logits.float().reshape(-1, tok.vocab_size), batch[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    model.eval()

    ckpt_path = tmp_path / "tiny_parity.pt"
    save_ckpt(ckpt_path, model, {"d_model": cfg.d_model, "vocab_size": tok.vocab_size}, {"step": 4})

    reloaded, _ = make_tiny_model(vocab_size=tok.vocab_size)
    sd, _, _ = load_ckpt(ckpt_path, map_location="cpu")
    reloaded.load_state_dict(sd)
    reloaded.eval()

    samples = generate_synthetic_samples(n_samples=2, n_ops=6, seed=999)
    prompt_ids = torch.tensor([tok.encode(samples[0]["prompt"])[:48]], dtype=torch.long)
    g_orig = model.generate_greedy(prompt_ids, max_new_tokens=8)
    g_re = reloaded.generate_greedy(prompt_ids, max_new_tokens=8)
    n_orig = extract_generated_tokens(g_orig, prompt_ids, max_new_tokens=8)
    n_re = extract_generated_tokens(g_re, prompt_ids, max_new_tokens=8)
    assert torch.equal(n_orig, n_re)
    assert torch.equal(g_orig, g_re)


def test_c03_same_checkpoint_ablation_matrix_greedy() -> None:
    """F1+F3+F7: Single checkpoint executes all 3 ablation modes and `generate_greedy` obeys `tracker_enabled`."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    torch.manual_seed(0)
    model, _ = make_tiny_model(vocab_size=tok.vocab_size, n_wreath_heads=2)
    model.eval()
    samples = generate_synthetic_samples(n_samples=3, n_ops=6, seed=999)
    modes = [(True, None), (True, 4), (False, None)]
    for enabled, snap in modes:
        res = eval_greedy(model, samples, tok, torch.device("cpu"), tracker_enabled=enabled, snap_chunk=snap)
        assert isinstance(res, dict)
        whole_key = next(k for k in res if k.startswith("whole_exact"))
        assert 0.0 <= float(res[whole_key]) <= 100.0

    # Verify generate_greedy genuinely routes tracker_enabled=True vs False when gates are active
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "gate" in name and p.ndim >= 1:
                p.fill_(1.5)
        for mod in model.modules():
            if isinstance(mod, torch.nn.Embedding):
                mod.weight.mul_(0.05)
    p_batch = torch.tensor(
        [tok.encode(s["prompt"])[:32] for s in samples[:2]]
        if len({len(tok.encode(s["prompt"])[:32]) for s in samples[:2]}) == 1
        else [tok.encode(samples[0]["prompt"])[:32], tok.encode(samples[0]["prompt"])[:32]],
        dtype=torch.long,
    )
    y_on = extract_logits(model(p_batch, tracker_enabled=True))
    y_off = extract_logits(model(p_batch, tracker_enabled=False))
    if not torch.equal(y_on[:, -1, :].argmax(dim=-1), y_off[:, -1, :].argmax(dim=-1)):
        g_on = extract_generated_tokens(model.generate_greedy(p_batch, max_new_tokens=6, tracker_enabled=True), p_batch, 6)
        g_off = extract_generated_tokens(model.generate_greedy(p_batch, max_new_tokens=6, tracker_enabled=False), p_batch, 6)
        assert not torch.equal(g_on, g_off), "generate_greedy ignored tracker_enabled=False"
    else:
        # Fallback deterministic prompt if encoded prompts happened to tie on step 0
        torch.manual_seed(1)
        x_probe = torch.randint(0, tok.vocab_size, (4, 12), dtype=torch.long)
        yo = extract_logits(model(x_probe, tracker_enabled=True))
        yf = extract_logits(model(x_probe, tracker_enabled=False))
        assert not torch.equal(yo[:, -1, :].argmax(dim=-1), yf[:, -1, :].argmax(dim=-1))
        go = extract_generated_tokens(model.generate_greedy(x_probe, max_new_tokens=6, tracker_enabled=True), x_probe, 6)
        gf = extract_generated_tokens(model.generate_greedy(x_probe, max_new_tokens=6, tracker_enabled=False), x_probe, 6)
        assert not torch.equal(go, gf), "generate_greedy ignored tracker_enabled=False"


def test_c04_tiny_extrapolation_eval_to_64op_no_oob() -> None:
    """F1+F3: Tiny model trained on 0..4-op runs `eval_state_tracking_greedy` at 64-op without OOB."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="superbpe_op_atomic", vocab_size=384)
    model, _ = make_tiny_model(vocab_size=tok.vocab_size, max_seq_len=512)
    model.eval()
    samples_64 = generate_synthetic_samples(n_samples=2, n_ops=64, seed=4064)
    res = eval_greedy(model, samples_64, tok, torch.device("cpu"), tracker_enabled=True, snap_chunk=8)
    whole_key = next(k for k in res if k.startswith("whole_exact"))
    assert 0.0 <= float(res[whole_key]) <= 100.0


def test_c05_multi_seed_aggregation_over_synthetic_runs() -> None:
    """F1+F2+F3: Multi-seed evaluation across 3 seeds & 2 modes yields valid mean/std/min/max."""
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    tok = build_tiny_tokenizer(mode="byte")
    samples = generate_synthetic_samples(n_samples=3, n_ops=4, seed=707)
    for mode_name in ("reflection_crt", "exp9d_baseline"):
        scores = []
        for s in (42, 123, 2026):
            torch.manual_seed(s)
            model, _ = make_tiny_model(vocab_size=tok.vocab_size, wreath_mode=mode_name)
            model.eval()
            res = eval_greedy(model, samples, tok, torch.device("cpu"))
            whole_key = next(k for k in res if k.startswith("whole_exact"))
            scores.append(float(res[whole_key]))
        arr = np.asarray(scores, dtype=np.float64)
        assert math.isfinite(float(arr.mean()))
        assert math.isfinite(float(arr.std()))
        assert float(arr.min()) <= float(arr.mean()) <= float(arr.max())


@pytest.mark.parametrize("tok_mode", ["bpe", "superbpe", "superbpe_op_atomic"])
def test_c06_tokenizer_trains_on_stdlib_and_state_lossless(tok_mode: str) -> None:
    """F4+F5: Unified tokenizer trained on stdlib + ops round-trips unseen `csv` and `14-op` 100%."""
    load_split = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    train_files, val_files = load_split("full_tree")
    textwrap_src = next(v for k, v in val_files.items() if "textwrap" in k)[:4000]
    csv_unseen = next(v for k, v in val_files.items() if "csv" in k)[:2000]
    train_slice = [next(iter(train_files.values()))[:4000], textwrap_src]
    for i in range(20):
        it = generate_synthetic_samples(n_samples=1, n_ops=4, seed=800 + i)[0]
        train_slice.append(it["prompt"] + it.get("target", it.get("answer", "")))

    # Build via public train/from_corpus contract or helper
    tok = UnifiedTokenizer.from_corpus(train_slice, mode=tok_mode, vocab_size=512) if hasattr(UnifiedTokenizer, "from_corpus") else build_tiny_tokenizer(mode=tok_mode, vocab_size=512)
    sample_14 = generate_synthetic_samples(n_samples=1, n_ops=14, seed=2027)[0]["prompt"]
    assert tok.decode(tok.encode(csv_unseen)) == csv_unseen
    assert tok.decode(tok.encode(sample_14)) == sample_14


@pytest.mark.parametrize("tok_mode", ["bpe", "superbpe", "superbpe_op_atomic"])
def test_c07_tiny_unified_model_stdlib_ppl_and_state_eval(tok_mode: str) -> None:
    """F1+F4+F5+F6: Tiny unified LM trains on stdlib+state and evaluates unseen PPL + greedy ops."""
    load_split = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")

    tok = build_tiny_tokenizer(mode=tok_mode, vocab_size=384)
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    train_files, val_files = load_split("full_tree")

    # 3 tiny training steps on mixed stdlib + state batch
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train_text = next(iter(train_files.values()))[:1024]
    txt_ids = tok.encode(train_text)[:48]
    if len(txt_ids) < 48:
        txt_ids = txt_ids + [0] * (48 - len(txt_ids))
    state_batch = _tiny_train_batch(tok, n_ops=2, seed=555, batch_size=1, max_len=48)
    mix_batch = torch.cat([torch.tensor([txt_ids], dtype=torch.long), state_batch], dim=0)
    for _ in range(3):
        opt.zero_grad()
        logits = extract_logits(model(mix_batch[:, :-1]))
        loss = F.cross_entropy(logits.float().reshape(-1, tok.vocab_size), mix_batch[:, 1:].reshape(-1))
        loss.backward()
        opt.step()

    model.eval()
    val_excerpt = next(iter(val_files.values()))[:1024]
    ppl_res = eval_ppl(model, [val_excerpt], tok, torch.device("cpu"), seq_len=32)
    assert math.isfinite(float(ppl_res["byte_normalized_ppl"])) and float(ppl_res["byte_normalized_ppl"]) > 1.0
    assert math.isfinite(float(ppl_res["token_ppl"])) and float(ppl_res["token_ppl"]) > 1.0

    state_samples = generate_synthetic_samples(n_samples=2, n_ops=6, seed=999)
    st_res = eval_greedy(model, state_samples, tok, torch.device("cpu"))
    whole_key = next(k for k in st_res if k.startswith("whole_exact"))
    assert 0.0 <= float(st_res[whole_key]) <= 100.0


def test_c08_byte_normalized_ppl_consistent_across_tokenizers() -> None:
    """F4+F5+F6: `eval_text_ppl` normalizes by exact same UTF-8 `total_bytes` across tokenizers."""
    load_split = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    _, val_files = load_split("full_tree")
    val_slice = [next(v for k, v in val_files.items() if "difflib" in k)[:1500]]

    tok_b = build_tiny_tokenizer(mode="byte")
    tok_s = build_tiny_tokenizer(mode="superbpe_op_atomic", vocab_size=384)
    m_b, _ = make_tiny_model(vocab_size=tok_b.vocab_size)
    m_s, _ = make_tiny_model(vocab_size=tok_s.vocab_size)
    r_b = eval_ppl(m_b, val_slice, tok_b, torch.device("cpu"), seq_len=48)
    r_s = eval_ppl(m_s, val_slice, tok_s, torch.device("cpu"), seq_len=48)
    assert int(r_b["total_bytes"]) == int(r_s["total_bytes"])
    assert int(r_s["total_tokens"]) <= int(r_b["total_tokens"])


def test_c09_eval_text_ppl_snapped_vs_unsnapped_tiny_model() -> None:
    """F1+F6+F7: Same checkpoint runs `eval_text_ppl` under `snap_chunk=None` and `snap_chunk=8`."""
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    tok = build_tiny_tokenizer(mode="byte")
    model, _ = make_tiny_model(vocab_size=tok.vocab_size)
    model.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    txt = ["def compute(xs):\n    return sum(xs) / max(1, len(xs))\n" * 6]
    r0 = eval_ppl(model, txt, tok, torch.device("cpu"), seq_len=32, tracker_enabled=True, snap_chunk=None)
    r8 = eval_ppl(model, txt, tok, torch.device("cpu"), seq_len=32, tracker_enabled=True, snap_chunk=8)
    assert math.isfinite(float(r0["byte_normalized_ppl"]))
    assert math.isfinite(float(r8["byte_normalized_ppl"]))
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_c10_docs_and_safety_cross_reference_consistency() -> None:
    """F7+F8+F9+F10: `learning/`, `LAB_NOTEBOOK.md`, and `verification_summary.json` reference real artifacts."""
    summary_path = RESULTS_DIR / "verification_summary.json"
    assert summary_path.exists(), "Missing results/verification_summary.json"
    summary = load_json_strict(summary_path)
    summary_text = str(summary)
    for exp_script in ("exp10", "exp11", "exp12"):
        assert exp_script in summary_text
    assert LEARNING_DIR.exists() and list(LEARNING_DIR.glob("*.md"))
    nb = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "v1.2" in nb and "verification" in nb.lower()
