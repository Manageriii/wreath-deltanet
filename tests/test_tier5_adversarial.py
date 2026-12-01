"""Tier 5 White-Box Adversarial Hardening Suite: scan parity, attention/mask corners, alternative Wreath modes, and eval/tokenizer edge cases."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from wreath_v12 import (
    Hybrid3to1WreathLM,
    HybridFullAttentionLayer,
    OpLevelTokenizer,
    UnifiedTokenizer,
    WreathConfig,
    WreathLinearLayer,
    build_state_tracking_dataset,
    chunk_parallel_delta_scan,
    chunk_parallel_group_scan,
    chunk_parallel_scalar_affine_scan,
    eval_state_tracking_greedy,
    eval_text_ppl,
    load_model_from_checkpoint,
    rot2d,
    sequential_delta_scan,
    sequential_group_scan,
    sequential_scalar_affine_scan,
    snap_rot2d_m,
    snap_to_exact_signed_perm,
)
from wreath_v12.eval_utils import _compute_token_byte_lengths


_CKPT_DIR = Path("checkpoints")
_TOK_DIR = _CKPT_DIR / "exp12_tokenizers"


# =====================================================================
# Group 1: Chunk-Parallel vs Sequential Scan Forward & Gradient Parity
# =====================================================================
def test_tier5_scan_forward_and_grad_parity() -> None:
    torch.manual_seed(501)

    # 1a. chunk_parallel_delta_scan vs sequential_delta_scan (non-multiple T=21, chunk=8)
    B, T, H, dk, dv = 2, 21, 3, 4, 6
    k = torch.nn.functional.normalize(torch.randn(B, T, H, dk), dim=-1).requires_grad_(True)
    v = torch.randn(B, T, H, dv, requires_grad=True)
    q = torch.nn.functional.normalize(torch.randn(B, T, H, dk), dim=-1).requires_grad_(True)
    alpha = torch.sigmoid(torch.randn(B, T, H)).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H)).requires_grad_(True)

    y_par = chunk_parallel_delta_scan(k, v, q, alpha, beta, precision="fp32", training=True, chunk_size=8)
    y_seq = sequential_delta_scan(k, v, q, alpha, beta, precision="fp32", training=True)
    assert torch.allclose(y_par, y_seq, atol=1e-4, rtol=1e-4)

    w = torch.randn_like(y_par)
    grads_par = torch.autograd.grad((y_par * w).sum(), (k, v, q, alpha, beta))
    grads_seq = torch.autograd.grad((y_seq * w).sum(), (k, v, q, alpha, beta))
    for gp, gs in zip(grads_par, grads_seq):
        assert torch.allclose(gp, gs, atol=1e-4, rtol=1e-4)

    # 1b. chunk_parallel_scalar_affine_scan vs sequential_scalar_affine_scan (T=19, chunk=4)
    cb = torch.sigmoid(torch.randn(B, 19, 3)).requires_grad_(True)
    wh = torch.randn(B, 19, 3, 2, requires_grad=True)
    init_s = torch.randn(B, 3, 2, requires_grad=True)
    s_par = chunk_parallel_scalar_affine_scan(cb, wh, init_s, precision="fp32", training=True, chunk_size=4)
    s_seq = sequential_scalar_affine_scan(cb, wh, init_s, precision="fp32", training=True)
    assert torch.allclose(s_par, s_seq, atol=1e-5, rtol=1e-5)

    ws = torch.randn_like(s_par)
    gp_sa = torch.autograd.grad((s_par * ws).sum(), (cb, wh, init_s))
    gs_sa = torch.autograd.grad((s_seq * ws).sum(), (cb, wh, init_s))
    for gp, gs in zip(gp_sa, gs_sa):
        assert torch.allclose(gp, gs, atol=1e-5, rtol=1e-5)

    # 1c. chunk_parallel_group_scan vs sequential_group_scan (orthogonal Householder & rot2d)
    M, d = 2, 4
    # Build near-orthogonal matrices via 2 Householder reflections
    u1 = torch.nn.functional.normalize(torch.randn(B, M, 17, d), dim=-1)
    u2 = torch.nn.functional.normalize(torch.randn(B, M, 17, d), dim=-1)
    eye = torch.eye(d).view(1, 1, 1, d, d)
    G_orth = torch.matmul(
        eye - 2.0 * u2.unsqueeze(-1) * u2.unsqueeze(-2),
        eye - 2.0 * u1.unsqueeze(-1) * u1.unsqueeze(-2),
    ).requires_grad_(True)

    # Unsnapped forward + backward parity
    u_par = chunk_parallel_group_scan(G_orth, snap_chunk_size=None, snap_mode="none", precision="fp32", training=True, scan_chunk_size=4)
    u_seq = sequential_group_scan(G_orth, snap_chunk_size=None, snap_mode="none", precision="fp32", training=True)
    assert torch.allclose(u_par, u_seq, atol=1e-4, rtol=1e-4)
    wg = torch.randn_like(u_par)
    g_par_u = torch.autograd.grad((u_par * wg).sum(), (G_orth,))[0]
    g_seq_u = torch.autograd.grad((u_seq * wg).sum(), (G_orth,))[0]
    assert torch.allclose(g_par_u, g_seq_u, atol=1e-4, rtol=1e-4)

    # Heterogeneous batch op_boundary forward parity (orthogonal & rot2d)
    bm = torch.zeros(B, 17, dtype=torch.bool)
    bm[0, [2, 3, 7, 13]] = True  # includes adjacent boundaries to exercise _thin_op_boundaries
    bm[1, [4, 10, 16]] = True
    u_par_op = chunk_parallel_group_scan(
        G_orth.detach(),
        snap_chunk_size=3,
        snap_mode="op_boundary",
        boundary_mask=bm,
        snap_fn=snap_to_exact_signed_perm,
        precision="fp32",
        training=False,
    )
    u_seq_op = sequential_group_scan(
        G_orth.detach(),
        snap_chunk_size=3,
        snap_mode="op_boundary",
        boundary_mask=bm,
        snap_fn=snap_to_exact_signed_perm,
        precision="fp32",
        training=False,
    )
    assert torch.allclose(u_par_op, u_seq_op, atol=1e-4, rtol=1e-4)

    # rot2d token-snapped & op_boundary forward parity
    th = torch.randn(B, M, 17)
    R2 = rot2d(th).requires_grad_(True)
    r_par_tok = chunk_parallel_group_scan(
        R2.detach(),
        snap_chunk_size=4,
        snap_mode="token",
        snap_fn=lambda x: snap_rot2d_m(x, M=12),
        precision="fp32",
        training=False,
    )
    r_seq_tok = sequential_group_scan(
        R2.detach(),
        snap_chunk_size=4,
        snap_mode="token",
        snap_fn=lambda x: snap_rot2d_m(x, M=12),
        precision="fp32",
        training=False,
    )
    assert torch.allclose(r_par_tok, r_seq_tok, atol=1e-4, rtol=1e-4)
    r_par_op = chunk_parallel_group_scan(
        R2.detach(),
        snap_chunk_size=3,
        snap_mode="op_boundary",
        boundary_mask=bm,
        snap_fn=lambda x: snap_rot2d_m(x, M=12),
        precision="fp32",
        training=False,
    )
    r_seq_op = sequential_group_scan(
        R2.detach(),
        snap_chunk_size=3,
        snap_mode="op_boundary",
        boundary_mask=bm,
        snap_fn=lambda x: snap_rot2d_m(x, M=12),
        precision="fp32",
        training=False,
    )
    assert torch.allclose(r_par_op, r_seq_op, atol=1e-4, rtol=1e-4)

    # 1d. Full Hybrid3to1WreathLM(use_chunk_parallel_scan=True) vs False forward + grad parity
    cfg_par = WreathConfig.reflection_crt(
        d_model=32, n_heads=4, n_wreath_heads=2, vocab_size=32,
        use_chunk_parallel_scan=True, scan_chunk_size=4, snap_chunk_size=None,
    )
    cfg_seq = WreathConfig.reflection_crt(
        d_model=32, n_heads=4, n_wreath_heads=2, vocab_size=32,
        use_chunk_parallel_scan=False, scan_chunk_size=4, snap_chunk_size=None,
    )
    m_par = Hybrid3to1WreathLM(cfg_par)
    m_seq = Hybrid3to1WreathLM(cfg_seq)
    m_seq.load_state_dict(m_par.state_dict())

    ids = torch.randint(1, 32, (2, 13))
    out_p = m_par(ids, tracker_enabled=True)
    out_s = m_seq(ids, tracker_enabled=True)
    assert torch.allclose(out_p["logits"], out_s["logits"], atol=1e-4, rtol=1e-4)
    assert torch.allclose(out_p["reg_loss"], out_s["reg_loss"], atol=1e-5, rtol=1e-5)

    (out_p["logits"].sum() + out_p["reg_loss"]).backward()
    (out_s["logits"].sum() + out_s["reg_loss"]).backward()
    for (np, pp), (ns, ps) in zip(m_par.named_parameters(), m_seq.named_parameters()):
        assert np == ns
        if pp.grad is None:
            assert ps.grad is None
        else:
            assert ps.grad is not None
            assert torch.allclose(pp.grad, ps.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch in {np}"


# =====================================================================
# Group 2: Attention Pos Encodings, Mask Boundaries, Left-Padding & Config Validation
# =====================================================================
def test_tier5_attention_pos_encodings_and_mask_boundaries() -> None:
    torch.manual_seed(502)

    # 2a. All non-default pos_encodings x 3 precisions + T > attn_window + abs_pos_emb wrap + all-zero mask row
    for pos_enc in ("nope", "alibi", "rope_scaled", "rope_sliding"):
        for prec in ("fp32", "bf16", "fp8_sim"):
            cfg = WreathConfig.reflection_crt(
                d_model=32,
                n_heads=4,
                n_wreath_heads=2,
                vocab_size=32,
                precision=prec,
                pos_encoding=pos_enc,
                rope_scale=2.0,
                attn_window=4 if pos_enc == "rope_sliding" else None,
                use_abs_pos_emb=True,
                max_pos_emb=6,
                use_chunk_parallel_scan=False,
            )
            lm = Hybrid3to1WreathLM(cfg)
            lm.train()
            ids = torch.randint(1, 32, (2, 10))  # T=10 > max_pos_emb=6 and > attn_window=4
            attn_mask = torch.ones((2, 10), dtype=torch.bool)
            attn_mask[0, :] = False  # All-zero attention_mask row must not produce NaN
            attn_mask[1, :3] = False  # Leading pad positions

            out = lm(ids, attention_mask=attn_mask)
            logits = out["logits"]
            assert logits.shape == (2, 10, 32)
            assert torch.isfinite(logits.float()).all(), f"Non-finite logits for {pos_enc}/{prec}"
            (logits.float().pow(2).mean() + 0.1 * out["reg_loss"].float()).backward()
            for name, param in lm.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name} ({pos_enc}/{prec})"

    # 2b. Direct HybridFullAttentionLayer sliding window causality & window bound
    cfg_sl = WreathConfig.reflection_crt(
        d_model=16, n_heads=2, n_wreath_heads=1, pos_encoding="rope_sliding", attn_window=3
    )
    attn = HybridFullAttentionLayer(cfg_sl).eval()
    x_a = torch.randn(1, 8, 16)
    x_b = x_a.clone()
    x_b[:, 0, :] += 5.0  # outside window=3 for query position t >= 3 (diff >= 3)
    with torch.no_grad():
        ya = attn(x_a)
        yb = attn(x_b)
    # Token 0 changed, so positions 0,1,2 differ; positions >= 3 must be unaffected (residual + window=3)
    assert torch.allclose(ya[:, 3:, :], yb[:, 3:, :], atol=1e-5)

    # 2c. Defect 2: Left-padding invariance with reg_mask_pad=True and reg_mask_pad=False + explicit attention_mask
    for rmp in (True, False):
        cfg_lp = WreathConfig.reflection_crt(
            d_model=32,
            n_heads=4,
            n_wreath_heads=2,
            vocab_size=32,
            reg_mask_pad=rmp,
            use_chunk_parallel_scan=False,
        )
        lm_lp = Hybrid3to1WreathLM(cfg_lp).eval()
        x_real = torch.tensor([[4, 7, 11, 15, 19]], dtype=torch.long)
        x_lpad = torch.tensor([[0, 0, 0, 4, 7, 11, 15, 19]], dtype=torch.long)
        x_rpad = torch.tensor([[4, 7, 11, 15, 19, 0, 0]], dtype=torch.long)
        with torch.no_grad():
            y_real = lm_lp(x_real)["logits"]
            y_lpad = lm_lp(x_lpad, attention_mask=(x_lpad != 0))["logits"][:, 3:]
            y_rpad = lm_lp(x_rpad, attention_mask=(x_rpad != 0))["logits"][:, :5]
        assert torch.allclose(y_real, y_lpad, atol=1e-4), f"Left-pad leak for reg_mask_pad={rmp}"
        assert torch.allclose(y_real, y_rpad, atol=1e-4), f"Right-pad mismatch for reg_mask_pad={rmp}"

    # Also verify householder_gear left-padding invariance
    cfg_hg = WreathConfig.reflection_crt(
        d_model=32,
        n_heads=2,
        n_wreath_heads=1,
        vocab_size=32,
        clk_gear_mode="householder_gear",
        n_wreath_swap_heads=0,
        clk_gear_dim=4,
        clk_gear_reflections=4,
        use_chunk_parallel_scan=False,
    )
    lm_hg = Hybrid3to1WreathLM(cfg_hg).eval()
    x_real = torch.tensor([[3, 6, 9, 12, 15]], dtype=torch.long)
    x_lpad = torch.tensor([[0, 0, 0, 3, 6, 9, 12, 15]], dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(
            lm_hg(x_real)["logits"],
            lm_hg(x_lpad, attention_mask=(x_lpad != 0))["logits"][:, 3:],
            atol=1e-4,
        )

    # 2d. Defect 3: Invalid odd d_head (RoPE) and odd clk_gear_dim / clk_gear_reflections < 2 (householder_gear)
    for rope_mode in ("rope", "rope_scaled", "rope_sliding"):
        with pytest.raises(ValueError, match="d_head"):
            WreathConfig.reflection_crt(
                d_model=12, n_heads=4, n_wreath_heads=1, d_rot=2, pos_encoding=rope_mode
            )
    # Odd d_head IS allowed for nope / alibi
    cfg_nope_odd = WreathConfig.reflection_crt(
        d_model=12, n_heads=4, n_wreath_heads=1, d_rot=2, pos_encoding="nope"
    )
    assert Hybrid3to1WreathLM(cfg_nope_odd)(torch.randint(1, 20, (1, 5)))["logits"].shape == (1, 5, 23)

    with pytest.raises(ValueError, match="clk_gear_dim"):
        WreathConfig.reflection_crt(
            clk_gear_mode="householder_gear",
            n_wreath_swap_heads=0,
            clk_gear_dim=3,
            clk_gear_reflections=4,
        )
    with pytest.raises(ValueError, match="clk_gear_reflections"):
        WreathConfig.reflection_crt(
            clk_gear_mode="householder_gear",
            n_wreath_swap_heads=0,
            clk_gear_dim=4,
            clk_gear_reflections=1,
        )


# =====================================================================
# Group 3: WreathLinearLayer Alternative Architectural Modes
# =====================================================================
def test_tier5_wreath_layer_alternative_modes() -> None:
    torch.manual_seed(503)

    # 3a. householder_gear: T=1, H == W vs H > W, tracker_enabled=False, finite grads
    for n_heads, clk_c_out_silu in ((2, False), (4, True)):
        cfg_hg = WreathConfig.reflection_crt(
            d_model=32,
            n_heads=n_heads,
            n_wreath_heads=2,
            vocab_size=32,
            clk_gear_mode="householder_gear",
            n_wreath_swap_heads=0,
            clk_gear_dim=4,
            clk_gear_reflections=4,
            clk_c_out_silu=clk_c_out_silu,
            clk_ortho_weight=0.1,
            clk_o12_weight=0.1,
            clk_anti_trap_weight=0.1,
            clk_beta_sparsity_weight=0.05,
            clk_beta_max1_weight=0.05,
            use_chunk_parallel_scan=False,
        )
        layer = WreathLinearLayer(cfg_hg, layer_idx=2)
        layer.train()
        # T=1 edge case
        x1 = torch.randn(2, 1, 32, requires_grad=True)
        y1, r1 = layer(x1, snap_c=None, disable_tracker=False)
        assert y1.shape == (2, 1, 32) and torch.isfinite(y1).all() and torch.isfinite(r1)
        # T=7 active & disabled tracker
        x7 = torch.randn(2, 7, 32, requires_grad=True)
        y_on, r_on = layer(x7, snap_c=4, disable_tracker=False)
        y_off, r_off = layer(x7, snap_c=None, disable_tracker=True)
        assert y_on.shape == (2, 7, 32) and y_off.shape == (2, 7, 32)
        assert float(r_off.item()) == 0.0
        assert not torch.allclose(y_on, y_off)
        (y_on.pow(2).mean() + r_on).backward()
        assert x7.grad is not None and torch.isfinite(x7.grad).all()

    # 3b. clk_discrete_basis=True
    cfg_disc = WreathConfig.reflection_crt(
        d_model=32,
        n_heads=4,
        n_wreath_heads=2,
        vocab_size=32,
        clk_discrete_basis=True,
        clk_entropy_weight=0.05,
        clk_prob_snap_pull_weight=0.05,
        clk_k0_prior_weight=0.02,
        use_chunk_parallel_scan=False,
    )
    lm_disc = Hybrid3to1WreathLM(cfg_disc)
    out_d = lm_disc(torch.randint(1, 32, (2, 9)))
    assert torch.isfinite(out_d["logits"]).all() and torch.isfinite(out_d["clk_ent"])
    (out_d["logits"].sum() + out_d["reg_loss"]).backward()
    assert lm_disc.lin2.w_clk_logits.weight.grad is not None

    # 3c. entangled_s & split_norm_s (including d_rot == d_head where tail_dim == 0)
    for csm, d_rot in (("entangled_s", 4), ("split_norm_s", 4), ("split_norm_s", 8)):
        cfg_s = WreathConfig.reflection_crt(
            d_model=32,
            n_heads=4,
            n_wreath_heads=2,
            d_rot=d_rot,
            vocab_size=32,
            decoupled_clock_channel=(csm == "split_norm_s"),
            clock_state_mode=csm,
            use_chunk_parallel_scan=False,
        )
        lm_s = Hybrid3to1WreathLM(cfg_s)
        out_s = lm_s(torch.randint(1, 32, (2, 9)), snap_chunk=4)
        assert out_s["logits"].shape == (2, 9, 32)
        assert torch.isfinite(out_s["logits"]).all()
        (out_s["logits"].sum() + out_s["reg_loss"]).backward()

    # 3d. Partial n_wreath_swap_heads (0 < S_w < W) & snap_mode="fixed_chunk"
    cfg_part = WreathConfig.reflection_crt(
        d_model=32,
        n_heads=4,
        n_wreath_heads=2,
        n_wreath_swap_heads=1,
        vocab_size=32,
        snap_mode="fixed_chunk",
        snap_chunk_size=3,
        use_chunk_parallel_scan=False,
    )
    lm_part = Hybrid3to1WreathLM(cfg_part)
    out_p = lm_part(torch.randint(1, 32, (2, 10)))
    assert torch.isfinite(out_p["logits"]).all()
    (out_p["logits"].sum() + out_p["reg_loss"]).backward()
    assert lm_part.lin2.w_hh_k.weight.grad is not None


# =====================================================================
# Group 4: eval_utils & Tokenizer Adversarial Corners + Defect 1, 4, 5 Regressions
# =====================================================================
def test_tier5_eval_utils_and_tokenizer_adversarial(tmp_path: Path) -> None:
    torch.manual_seed(504)
    tok_op_atom = UnifiedTokenizer.load(_TOK_DIR / "superbpe_op_atomic")
    model, cfg, _ = load_model_from_checkpoint(
        _CKPT_DIR / "exp12_unified_wreath_mixed_superbpe_op_atomic_seed42.pt",
        map_location="cpu",
    )

    # 4a. Defect 1: eval_text_ppl handles single-token non-empty texts cleanly via BOS prepending
    for single_tok_txt in ("a, b = b, a", "def", "x"):
        res = eval_text_ppl(model, single_tok_txt, tok_op_atom, torch.device("cpu"), seq_len=32)
        assert res["total_tokens"] == 1
        assert res["total_bytes"] == len(single_tok_txt.encode("utf-8"))
        assert math.isfinite(res["byte_normalized_ppl"])
        assert res["byte_normalized_ppl"] == pytest.approx(2.0 ** res["bpb"], rel=1e-6)

    res_dict1 = eval_text_ppl(model, {"one": "x"}, tok_op_atom, torch.device("cpu"), seq_len=32)
    assert res_dict1["total_tokens"] == 1 and res_dict1["total_bytes"] == 1

    res_list1 = eval_text_ppl(model, ["def"], tok_op_atom, torch.device("cpu"), seq_len=32)
    assert res_list1["total_tokens"] == 1 and res_list1["total_bytes"] == 3

    # Truly empty inputs still raise ValueError
    for empty_in in ("", {}, {"a": ""}, [""], []):
        with pytest.raises(ValueError):
            eval_text_ppl(model, empty_in, tok_op_atom, torch.device("cpu"), seq_len=32)

    # 4b. eval_text_ppl with stride < seq_len, list[int], and 1D torch.Tensor inputs
    sample_ids = tok_op_atom.encode("def add(x, y):\n    return x + y\n")
    res_list_ids = eval_text_ppl(model, sample_ids, tok_op_atom, torch.device("cpu"), seq_len=6, stride=3)
    res_tensor_ids = eval_text_ppl(
        model, torch.tensor(sample_ids, dtype=torch.long), tok_op_atom, torch.device("cpu"), seq_len=6, stride=3
    )
    assert res_list_ids["total_tokens"] == res_tensor_ids["total_tokens"]
    assert res_list_ids["total_bytes"] == res_tensor_ids["total_bytes"]
    assert res_list_ids["byte_normalized_ppl"] == pytest.approx(res_tensor_ids["byte_normalized_ppl"], rel=1e-6)

    # 4c. _compute_token_byte_lengths on 4-byte UTF-8 emojis across all saved tokenizer modes
    emoji_text = "\U0001f9ea\U0001f680\u2603hello\U0001f40d"
    expected_utf8_len = len(emoji_text.encode("utf-8"))
    for mode in ("byte", "bpe", "superbpe", "superbpe_op_atomic"):
        t_mode = UnifiedTokenizer.load(_TOK_DIR / mode)
        e_ids = t_mode.encode(emoji_text)
        byte_lens = _compute_token_byte_lengths(e_ids, t_mode)
        assert sum(byte_lens) == expected_utf8_len, f"{mode}: {sum(byte_lens)} != {expected_utf8_len}"
        assert t_mode.decode(e_ids) == emoji_text

    # 4d. Defect 4: UnifiedTokenizer bpe/byte _nl_containing_ids parity before & after save/load
    corpus = ["def f():\n    return 1\n" * 6, "a = 1\nb = 2\n" * 6]
    for mode in ("byte", "bpe"):
        t_mem = UnifiedTokenizer.from_corpus(corpus, mode=mode, vocab_size=280 if mode == "bpe" else 259)
        save_dir = tmp_path / f"tok_{mode}"
        t_mem.save(save_dir)
        t_disk = UnifiedTokenizer.load(save_dir)
        assert t_mem._nl_containing_ids == t_disk._nl_containing_ids
        assert t_mem.newline_token_id in t_mem._nl_containing_ids

    # Special strings, NUL byte, add_bos/add_eos, skip_special_tokens=False, out-of-range IDs
    for special_txt in ("<PAD><BOS><EOS>", "\x00\x01\x02", "a\x00b\n\U0001f680"):
        assert tok_op_atom.decode(tok_op_atom.encode(special_txt)) == special_txt
    wrapped_ids = tok_op_atom.encode("x = 1", add_bos=True, add_eos=True)
    assert wrapped_ids[0] == tok_op_atom.bos_token_id
    assert wrapped_ids[-1] == tok_op_atom.eos_token_id
    dec_with_spec = tok_op_atom.decode(wrapped_ids, skip_special_tokens=False)
    assert dec_with_spec == "<BOS>x = 1<EOS>"
    assert tok_op_atom.decode([-5, 999999]) == ""

    # 4e. Defect 5: eval_state_tracking_greedy n_ops=0, mixed horizons, and generate_greedy input-shape parity
    op_tok = OpLevelTokenizer()
    s0 = build_state_tracking_dataset(2, n_ops=0, seed=510, tokenizer=op_tok)
    res0 = eval_state_tracking_greedy(
        model if model.config.vocab_size == op_tok.vocab_size else Hybrid3to1WreathLM(
            WreathConfig.reflection_crt(d_model=32, n_heads=2, n_wreath_heads=1, vocab_size=op_tok.vocab_size)
        ),
        s0,
        op_tok,
        torch.device("cpu"),
        check_ops=[0],
        eval_probe=True,
    )
    assert "op_0" in res0["per_op"] and "op_0" in res0["causal_probe_per_op"]

    s4 = build_state_tracking_dataset(1, n_ops=4, seed=511, tokenizer=tok_op_atom)
    s2 = build_state_tracking_dataset(1, n_ops=2, seed=512, tokenizer=tok_op_atom)
    with pytest.raises(ValueError, match="Mixed sample horizons"):
        eval_state_tracking_greedy(model, s4 + s2, tok_op_atom, torch.device("cpu"), check_ops=None)

    res_mix = eval_state_tracking_greedy(
        model, s4 + s2, tok_op_atom, torch.device("cpu"), check_ops=[0, 2], eval_probe=True
    )
    assert set(res_mix["per_op"].keys()) == {"op_0", "op_2"}
    assert set(res_mix["causal_probe_per_op"].keys()) == {"op_0", "op_2"}

    with pytest.raises(ValueError):
        eval_state_tracking_greedy(model, s4 + s2, tok_op_atom, torch.device("cpu"), check_ops=[99])

    # generate_greedy 1D tensor, 2D tensor, and list[list[int]] trailing pad_id stripping consistency
    pad_id = tok_op_atom.pad_token_id
    g_1d = model.generate_greedy(torch.tensor([1, 5, 9, pad_id, pad_id]), max_new_tokens=4, pad_token_id=pad_id)
    g_2d = model.generate_greedy(torch.tensor([[1, 5, 9, pad_id, pad_id]]), max_new_tokens=4, pad_token_id=pad_id)
    g_ls = model.generate_greedy([[1, 5, 9, pad_id, pad_id]], max_new_tokens=4, pad_token_id=pad_id)
    g_clean = model.generate_greedy([[1, 5, 9]], max_new_tokens=4, pad_token_id=pad_id)
    assert torch.equal(g_1d, g_2d[0])
    assert torch.equal(g_2d, g_ls)
    assert torch.equal(g_2d, g_clean)
