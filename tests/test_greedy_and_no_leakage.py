"""M3 Suite 2: Strict greedy autoregressive eval, no-gold guards, causal & data zero-leakage."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch

from wreath_v12 import (
    DEFAULT_EVAL_SEEDS,
    DEFAULT_TRAIN_SEED,
    TRAIN_MODULES,
    VALID_MODES,
    VAL_MODULES,
    Hybrid3to1WreathLM,
    OpLevelTokenizer,
    UnifiedTokenizer,
    WreathConfig,
    assert_clean_eval_prompt,
    assert_disjoint_splits,
    assert_no_gold_intermediates,
    build_state_tracking_dataset,
    eval_state_tracking_greedy,
    eval_text_ppl,
    load_stdlib_split,
    sample_varlen_state_batch,
    verify_zero_leakage,
)


_TOK_ROOT = Path("checkpoints/exp12_tokenizers")


def _tiny_lm(vocab_size: int, pad_token_id: int = 0) -> Hybrid3to1WreathLM:
    cfg = WreathConfig.reflection_crt(
        d_model=32,
        n_heads=2,
        n_wreath_heads=1,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
        use_chunk_parallel_scan=False,
    )
    model = Hybrid3to1WreathLM(cfg)
    model.eval()
    return model


def test_no_gold_intermediates_and_clean_eval_prompt_rejections() -> None:
    clean = "a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: "
    assert_no_gold_intermediates(clean)

    tok = OpLevelTokenizer()
    clean_ids = tok.encode(clean)
    assert_clean_eval_prompt(clean, tokenizer=tok, prompt_ids=clean_ids)

    poisoned_prompts = [
        "a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: 2,1,3,4",
        "a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: 2,1,3,4\nb, c = c, b\n# out: ",
        "a, b, c, t = 1, 2, 3, 4\n# out: \n# out: ",
        "a, b, c, t = 1, 2, 3, 4\n# out: \na, b = b, a",
    ]
    for bad in poisoned_prompts:
        with pytest.raises(ValueError):
            assert_no_gold_intermediates(bad)
        with pytest.raises(ValueError):
            assert_clean_eval_prompt(bad)

    # Clean text string paired with poisoned prompt_ids must be rejected
    poisoned_ids = tok.encode("a, b, c, t = 1, 2, 3, 4\na, b = b, a\n# out: 2,1,3,4")
    with pytest.raises(ValueError):
        assert_clean_eval_prompt(clean, tokenizer=tok, prompt_ids=poisoned_ids)


def test_eval_state_tracking_greedy_rejects_poisoned_and_empty_inputs() -> None:
    tok = OpLevelTokenizer()
    model = _tiny_lm(tok.vocab_size, tok.pad_token_id)

    with pytest.raises(ValueError):
        eval_state_tracking_greedy(model, [], tok, torch.device("cpu"))

    base_item = build_state_tracking_dataset(1, n_ops=2, seed=401, tokenizer=tok)[0]

    # Poisoned prompt string
    bad_prompt_item = dict(base_item)
    bad_prompt_item["prompt"] = base_item["prompt"] + "1,2,3,4"
    with pytest.raises(ValueError):
        eval_state_tracking_greedy(model, [bad_prompt_item], tok, torch.device("cpu"))

    # Mid-prompt gold intermediate
    mid_item = dict(base_item)
    mid_item["prompt"] = "a, b, c, t = 1, 2, 3, 4\n# out: 1,2,3,4\na, b = b, a\n# out: "
    with pytest.raises(ValueError):
        eval_state_tracking_greedy(model, [mid_item], tok, torch.device("cpu"))

    # Clean prompt string paired with poisoned prompt_ids
    bad_ids_item = dict(base_item)
    bad_ids_item["prompt_ids"] = tok.encode(base_item["prompt"] + "0,0,0,0")
    with pytest.raises(ValueError):
        eval_state_tracking_greedy(model, [bad_ids_item], tok, torch.device("cpu"))


def test_generate_greedy_determinism_eos_and_batched_parity() -> None:
    torch.manual_seed(21)
    tok = OpLevelTokenizer()
    model = _tiny_lm(tok.vocab_size, tok.pad_token_id)

    p_short = tok.encode(build_state_tracking_dataset(1, n_ops=2, seed=501, tokenizer=tok)[0]["prompt"])
    p_long = tok.encode(build_state_tracking_dataset(1, n_ops=6, seed=502, tokenizer=tok)[0]["prompt"])
    assert len(p_short) < len(p_long)

    # Determinism & max_new_tokens
    g_a = model.generate_greedy(torch.tensor(p_short), max_new_tokens=6, eos_token_id=None)
    g_b = model.generate_greedy(torch.tensor(p_short), max_new_tokens=6, eos_token_id=None)
    assert g_a.shape == (6,)
    assert torch.equal(g_a, g_b)

    # EOS handling stops and right-pads with pad_token_id
    first_tok = int(g_a[0].item())
    eos_id = first_tok if first_tok != tok.pad_token_id else 2
    g_eos = model.generate_greedy(
        torch.tensor(p_short), max_new_tokens=6, eos_token_id=eos_id, pad_token_id=tok.pad_token_id
    )
    if first_tok != tok.pad_token_id:
        assert int(g_eos[0].item()) == eos_id
        assert all(int(t) == tok.pad_token_id for t in g_eos[1:].tolist())

    # Batched vs unbatched parity with heterogeneous lengths
    pad_len = len(p_long)
    padded_2d = torch.full((2, pad_len), tok.pad_token_id, dtype=torch.long)
    padded_2d[0, : len(p_short)] = torch.tensor(p_short, dtype=torch.long)
    padded_2d[1, : len(p_long)] = torch.tensor(p_long, dtype=torch.long)

    g_batched = model.generate_greedy(padded_2d, max_new_tokens=6, pad_token_id=tok.pad_token_id)
    g_list = model.generate_greedy([p_short, p_long], max_new_tokens=6, pad_token_id=tok.pad_token_id)
    g_u0 = model.generate_greedy(torch.tensor(p_short), max_new_tokens=6, pad_token_id=tok.pad_token_id)
    g_u1 = model.generate_greedy(torch.tensor(p_long), max_new_tokens=6, pad_token_id=tok.pad_token_id)

    assert torch.equal(g_batched, g_list)
    assert torch.equal(g_batched[0], g_u0)
    assert torch.equal(g_batched[1], g_u1)

    # eval_state_tracking_greedy batched (batch_size=None) vs unbatched (batch_size=1) parity
    samples = build_state_tracking_dataset(4, n_ops=4, seed=503, tokenizer=tok)
    res_batched = eval_state_tracking_greedy(model, samples, tok, torch.device("cpu"), batch_size=None)
    res_unbatched = eval_state_tracking_greedy(model, samples, tok, torch.device("cpu"), batch_size=1)
    assert res_batched == res_unbatched


def test_cross_tokenizer_prompt_ids_realignment_with_eval_probe() -> None:
    torch.manual_seed(33)
    op_tok = OpLevelTokenizer()
    u_tok = UnifiedTokenizer.load(_TOK_ROOT / "superbpe_op_atomic")
    model = _tiny_lm(u_tok.vocab_size, u_tok.pad_token_id)

    # Generate items encoded with OpLevelTokenizer (different token IDs than UnifiedTokenizer)
    samples = build_state_tracking_dataset(3, n_ops=4, seed=604, tokenizer=op_tok)
    res = eval_state_tracking_greedy(
        model,
        samples,
        tokenizer=u_tok,
        device=torch.device("cpu"),
        eval_probe=True,
    )
    assert 0.0 <= res["whole_exact"] <= 100.0
    assert "causal_probe_per_op" in res
    assert "op_4" in res["causal_probe_per_op"]
    assert 0.0 <= res["causal_probe_per_op"]["op_4"] <= 100.0


def test_causal_no_future_leakage_across_tracker_and_snap_modes() -> None:
    torch.manual_seed(44)
    model = _tiny_lm(vocab_size=32)
    x1 = torch.randint(1, 32, (2, 16), dtype=torch.long)
    x2 = x1.clone()
    x2[:, 8:] = ((x2[:, 8:] + 7) % 31) + 1

    for enabled, snap in ((True, None), (False, None), (True, 4)):
        y1 = model.forward(x1, tracker_enabled=enabled, snap_chunk=snap)["logits"]
        y2 = model.forward(x2, tracker_enabled=enabled, snap_chunk=snap)["logits"]
        assert torch.allclose(y1[:, :8, :], y2[:, :8, :], atol=1e-5), (
            f"Causal leakage for tracker_enabled={enabled}, snap_chunk={snap}"
        )


def test_eval_text_ppl_clamp_identity_and_exact_val_bytes_all_modes() -> None:
    # Extreme logits > 50 nats/byte clamp identity check
    class _ExtremeDummyLM(torch.nn.Module):
        def __init__(self, vocab_size: int) -> None:
            super().__init__()
            self.config = WreathConfig.deltanet(d_model=16, n_heads=2, vocab_size=vocab_size)
            self._v = vocab_size

        def forward(self, input_ids: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
            B, T = input_ids.shape
            logits = torch.full((B, T, self._v), -1000.0, dtype=torch.float32)
            # Assign +1000 to token 0 while text never emits pad token 0 -> huge CE >> 50 nats/byte
            logits[..., 0] = 1000.0
            return {"logits": logits}

    u_byte = UnifiedTokenizer.load(_TOK_ROOT / "byte")
    dummy = _ExtremeDummyLM(u_byte.vocab_size)
    res_extreme = eval_text_ppl(dummy, "def f(x):\n    return x + 1\n", u_byte, torch.device("cpu"), seq_len=16)
    expected_bpb = 50.0 / math.log(2.0)
    assert res_extreme["bpb"] == pytest.approx(expected_bpb, rel=1e-9)
    assert res_extreme["byte_normalized_ppl"] == pytest.approx(2.0 ** expected_bpb, rel=1e-9)
    assert math.isfinite(res_extreme["byte_normalized_ppl"])

    # Exact 187,376 UTF-8 bytes accounting across all 4 tokenizer modes on full VAL_MODULES
    _, val_files = load_stdlib_split("full_tree")
    expected_val_bytes = sum(len(txt.encode("utf-8")) for txt in val_files.values())
    assert expected_val_bytes == 187376

    for mode in VALID_MODES:
        tok = UnifiedTokenizer.load(_TOK_ROOT / mode)
        tiny = _tiny_lm(tok.vocab_size, tok.pad_token_id)
        ppl_res = eval_text_ppl(
            tiny,
            val_files,
            tok,
            torch.device("cpu"),
            seq_len=160,
            batch_size=32,
        )
        assert ppl_res["total_bytes"] == 187376, f"Mode {mode} reported {ppl_res['total_bytes']}"
        assert ppl_res["byte_normalized_ppl"] == pytest.approx(2.0 ** ppl_res["bpb"], rel=1e-9)


def test_zero_data_leakage_stdlib_and_synthetic_splits() -> None:
    train_files, val_files = load_stdlib_split("full_tree")
    assert len(train_files) == 20
    assert len(val_files) == 4
    assert sum(len(v.encode("utf-8")) for v in train_files.values()) == 568082
    assert sum(len(v.encode("utf-8")) for v in val_files.values()) == 187376

    train_prefixes = {k.split("/")[0].replace(".py", "") for k in train_files}
    val_prefixes = {k.split("/")[0].replace(".py", "") for k in val_files}
    for mod in TRAIN_MODULES:
        assert mod.split(".")[0] in train_prefixes
    for mod in VAL_MODULES:
        assert mod.split(".")[0] in val_prefixes

    report = verify_zero_leakage(train_files, val_files, raise_on_error=True)
    assert report["zero_leakage_verified"] is True
    assert report["shared_keys"] == []
    assert report["shared_filenames"] == []
    assert report["shared_roots"] == []
    assert report["shared_hashes"] == []

    # Synthetic negative leakage rejections
    clean_train = {"mod_a.py": "alpha = 1\n"}
    clean_val = {"mod_b.py": "beta = 2\n"}
    assert verify_zero_leakage(clean_train, clean_val)["zero_leakage_verified"] is True

    # Shared key
    with pytest.raises(ValueError):
        verify_zero_leakage(clean_train, {"mod_a.py": "beta = 2\n"})
    # Shared filename in different subdirs
    with pytest.raises(ValueError):
        verify_zero_leakage({"pkg1/util.py": "x = 1\n"}, {"pkg2/util.py": "y = 2\n"})
    # Shared module root
    with pytest.raises(ValueError):
        verify_zero_leakage({"pkg/a.py": "x = 1\n"}, {"pkg/b.py": "y = 2\n"})
    # Shared SHA-256 content
    with pytest.raises(ValueError):
        verify_zero_leakage({"a.py": "same = 1\n"}, {"b.py": "same = 1\n"})
    # Path traversal
    with pytest.raises(ValueError):
        verify_zero_leakage(clean_train, {"../secret.py": "x = 1\n"})
    # Dynamic privacy string inside key (no banned literals)
    dyn_priv_key = ("/" + "Us" + "ers/") + "alice/leak.py"
    with pytest.raises(ValueError):
        verify_zero_leakage(clean_train, {dyn_priv_key: "x = 1\n"})

    # Synthetic train/eval split disjointness & max_train_ops <= 12 vs 14/32/64/128-op eval
    tok = OpLevelTokenizer()
    train_items = build_state_tracking_dataset(30, n_ops=6, seed=DEFAULT_TRAIN_SEED, tokenizer=tok)
    for h in (6, 14, 32, 64, 128):
        eval_items = build_state_tracking_dataset(20, n_ops=h, seed=DEFAULT_EVAL_SEEDS[h], tokenizer=tok)
        assert_disjoint_splits(train_items, eval_items)
        assert all(len(it["lines"]) == h + 1 for it in eval_items)
        assert all(len(it["prompt"].splitlines()) == h + 2 for it in eval_items)

    with pytest.raises(ValueError):
        assert_disjoint_splits(train_items, train_items[:1])

    rng = random.Random(DEFAULT_TRAIN_SEED)
    for _ in range(5):
        _, _, _, batch_items = sample_varlen_state_batch(8, max_ops=12, device="cpu", py_rng=rng, tokenizer=tok)
        assert max(it["n_ops"] for it in batch_items) <= 12


def test_lossless_tokenizer_roundtrip_all_four_saved_modes() -> None:
    train_files, val_files = load_stdlib_split("full_tree")
    state_samples = [
        build_state_tracking_dataset(4, n_ops=h, seed=DEFAULT_EVAL_SEEDS[h])
        for h in (14, 32, 64)
    ]

    for mode in VALID_MODES:
        tok = UnifiedTokenizer.load(_TOK_ROOT / mode)
        for key, text in train_files.items():
            assert tok.decode(tok.encode(text)) == text, f"{mode} failed train {key}"
        for key, text in val_files.items():
            assert tok.decode(tok.encode(text)) == text, f"{mode} failed val {key}"
        for ds in state_samples:
            for it in ds:
                full_str = it["prompt"] + it["answer"]
                assert tok.decode(tok.encode(full_str)) == full_str
