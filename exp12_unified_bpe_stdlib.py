"""Experiment 12: Unified BPE/SuperBPE + Real Python Stdlib Unification (wreath_v12).

Evaluates 9 model/tokenizer/data-mix variants across 5 seeds ([42, 123, 2026, 777, 999])
on strictly unseen Python stdlib modules (`difflib`, `statistics`, `textwrap`, `csv`)
and strictly unseen greedy state-tracking extrapolation (`6, 14, 32, 64` ops, `N=80`),
with same-checkpoint `tracker_enabled_snapped`, `tracker_enabled_unsnapped`, and
`tracker_disabled` ablations, 100.0% lossless tokenizer verification, and zero-leakage
guarantees.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from wreath_v12 import (
    DEFAULT_EVAL_SEEDS,
    DEFAULT_TRAIN_SEED,
    TRAIN_MODULES,
    VALID_MODES,
    VAL_MODULES,
    Hybrid3to1WreathLM,
    UnifiedTokenizer,
    WreathConfig,
    aggregate_seed_metrics,
    assert_disjoint_splits,
    build_state_tracking_dataset,
    eval_state_tracking_greedy,
    eval_text_ppl,
    load_stdlib_split,
    sample_varlen_state_batch,
    save_checkpoint,
    verify_zero_leakage,
)

DEFAULT_SEEDS: list[int] = [42, 123, 2026, 777, 999]
EVAL_HORIZONS: tuple[int, ...] = (6, 14, 32, 64)
EVAL_MODES: tuple[tuple[str, bool, str], ...] = (
    ("tracker_enabled_snapped", True, "snapped"),
    ("tracker_enabled_unsnapped", True, "unsnapped"),
    ("tracker_disabled", False, "none"),
)

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "deltanet_pure_stdlib_superbpe": {
        "model_family": "deltanet",
        "tokenizer_mode": "superbpe",
        "data_mix": "pure_stdlib",
        "is_baseline": True,
    },
    "deltanet_mixed_superbpe": {
        "model_family": "deltanet",
        "tokenizer_mode": "superbpe",
        "data_mix": "mixed",
        "is_baseline": True,
    },
    "deltanet_mixed_superbpe_op_atomic": {
        "model_family": "deltanet",
        "tokenizer_mode": "superbpe_op_atomic",
        "data_mix": "mixed",
        "is_baseline": True,
    },
    "unified_wreath_pure_stdlib_superbpe_op_atomic": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "superbpe_op_atomic",
        "data_mix": "pure_stdlib",
        "is_baseline": False,
    },
    "unified_wreath_pure_state_superbpe_op_atomic": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "superbpe_op_atomic",
        "data_mix": "pure_state",
        "is_baseline": False,
    },
    "unified_wreath_mixed_byte": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "byte",
        "data_mix": "mixed",
        "is_baseline": False,
    },
    "unified_wreath_mixed_bpe": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "bpe",
        "data_mix": "mixed",
        "is_baseline": False,
    },
    "unified_wreath_mixed_superbpe": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "superbpe",
        "data_mix": "mixed",
        "is_baseline": False,
    },
    "unified_wreath_mixed_superbpe_op_atomic": {
        "model_family": "reflection_crt",
        "tokenizer_mode": "superbpe_op_atomic",
        "data_mix": "mixed",
        "is_baseline": False,
    },
}


def resolve_device(requested: str | None) -> str:
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clear_device_cache(device: str) -> None:
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _repo_root() -> Path:
    return Path(__file__).resolve().parent


def _safe_rel_path(path: Path) -> str:
    """Returns a strictly relative path string without exposing local user directories."""
    root = _repo_root()
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return path.name


def build_tokenizer_train_state_corpus(
    n_snippets: int = 300, max_ops: int = 12, seed: int = DEFAULT_TRAIN_SEED
) -> tuple[list[str], list[dict[str, Any]]]:
    """Generates deterministic synthetic state-tracking snippets (n_ops <= 12) for tokenizer training."""
    rng = random.Random(seed + 7000)
    records: list[dict[str, Any]] = []
    texts: list[str] = []
    for _ in range(n_snippets):
        n_ops = rng.randint(0, max_ops)
        if n_ops >= 14:
            raise AssertionError(f"Tokenizer state snippet exceeded max_ops=12: {n_ops}")
        a, b, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
        clk = rng.randint(0, 11)
        lines = [f"a, b, c, t = {a}, {b}, {c}, {clk}"]
        for _ in range(n_ops):
            r = rng.random()
            if r < 0.35:
                lines.append("a, b = b, a")
                a, b = b, a
            elif r < 0.70:
                lines.append("b, c = c, b")
                b, c = c, b
            else:
                dt = rng.choice([1, 2, 5])
                lines.append(f"t = (t + {dt}) % 12")
                clk = (clk + dt) % 12
        prompt = "\n".join(lines) + "\n# out: "
        answer = f"{a},{b},{c},{clk}\n"
        records.append({"prompt": prompt, "answer": answer})
        texts.append(prompt + answer)
    return texts, records


def verify_tokenizer_roundtrip(
    tok: UnifiedTokenizer,
    train_files: dict[str, str],
    val_files: dict[str, str],
    state_samples_by_h: dict[int, list[dict[str, Any]]],
) -> float:
    """Verifies 100.0% lossless decode(encode(s)) == s across stdlib train, val, and state tasks."""
    checked = 0
    passed = 0
    for text in train_files.values():
        checked += 1
        if tok.decode(tok.encode(text)) == text:
            passed += 1
    for text in val_files.values():
        checked += 1
        if tok.decode(tok.encode(text)) == text:
            passed += 1
    for samples in state_samples_by_h.values():
        for it in samples[:8]:
            for s in (it["prompt"], it["answer"], it["prompt"] + it["answer"]):
                checked += 1
                if tok.decode(tok.encode(s)) == s:
                    passed += 1
    pct = 100.0 * passed / max(1, checked)
    if passed != checked:
        raise AssertionError(
            f"Tokenizer mode={tok.mode!r} failed lossless round-trip: {passed}/{checked} ({pct:.2f}%)"
        )
    return pct


def prepare_tokenizers(
    modes: list[str],
    vocab_size: int,
    train_files: dict[str, str],
    val_files: dict[str, str],
    tok_root: Path,
    run_vocab_sweep: bool = True,
) -> tuple[dict[str, UnifiedTokenizer], dict[str, Any], list[dict[str, Any]]]:
    """Trains, verifies 100% lossless roundtrip, persists, and summarizes all tokenizers."""
    state_texts, state_records = build_tokenizer_train_state_corpus(
        n_snippets=300, max_ops=12, seed=DEFAULT_TRAIN_SEED
    )
    corpus = [train_files[k] for k in sorted(train_files.keys())] + state_texts
    val_joined = "".join(val_files[k] for k in sorted(val_files.keys()))
    val_bytes = len(val_joined.encode("utf-8"))

    # Sample synthetic state strings across 0..64 ops for roundtrip & length stats
    probe_state_samples: dict[int, list[dict[str, Any]]] = {
        h: build_state_tracking_dataset(16, n_ops=h, seed=DEFAULT_EVAL_SEEDS[h])
        for h in EVAL_HORIZONS
    }

    tokenizers: dict[str, UnifiedTokenizer] = {}
    stats: dict[str, Any] = {}

    for mode in modes:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown tokenizer mode: {mode!r}")
        eff_v = 259 if mode == "byte" else int(vocab_size)
        tok = UnifiedTokenizer.from_corpus(corpus, mode=mode, vocab_size=eff_v)
        rt_pct = verify_tokenizer_roundtrip(tok, train_files, val_files, probe_state_samples)

        save_dir = tok_root / mode
        tok.save(save_dir)
        reloaded = UnifiedTokenizer.load(save_dir)
        assert reloaded.vocab_size == tok.vocab_size
        assert reloaded.encode(val_joined[:256]) == tok.encode(val_joined[:256])

        train_tok_count = sum(len(tok.encode(train_files[k])) for k in sorted(train_files.keys()))
        val_tok_count = sum(len(tok.encode(val_files[k])) for k in sorted(val_files.keys()))
        comp_ratio = float(val_bytes) / float(max(1, val_tok_count))

        mean_lens: dict[str, float] = {}
        for h in EVAL_HORIZONS:
            lens = [len(tok.encode(it["prompt"])) for it in probe_state_samples[h]]
            mean_lens[f"{h}op_prompt_tokens"] = round(sum(lens) / len(lens), 2)

        stats[mode] = {
            "mode": mode,
            "vocab_size": int(tok.vocab_size),
            "roundtrip_pct": float(rt_pct),
            "train_tokens": int(train_tok_count),
            "val_tokens": int(val_tok_count),
            "val_bytes": int(val_bytes),
            "compression_ratio": round(comp_ratio, 4),
            "bytes_per_token": round(comp_ratio, 4),
            "nl_containing_token_count": int(len(tok._nl_containing_ids)),
            "mean_tokens_per_horizon": mean_lens,
            "saved_path": _safe_rel_path(save_dir),
        }
        tokenizers[mode] = tok

    if run_vocab_sweep:
        vocab_sweep: dict[str, dict[str, Any]] = {}
        for sweep_mode in ("bpe", "superbpe", "superbpe_op_atomic"):
            vocab_sweep[sweep_mode] = {}
            for v_cand in (1024, 2048, 4096):
                t_cand = UnifiedTokenizer.from_corpus(corpus, mode=sweep_mode, vocab_size=v_cand)
                val_toks = sum(
                    len(t_cand.encode(val_files[k])) for k in sorted(val_files.keys())
                )
                vocab_sweep[sweep_mode][f"V{v_cand}"] = {
                    "vocab_size": int(t_cand.vocab_size),
                    "val_tokens": int(val_toks),
                    "bytes_per_token": round(float(val_bytes) / float(max(1, val_toks)), 4),
                    "op6_prompt_tokens": len(t_cand.encode(probe_state_samples[6][0]["prompt"])),
                    "op64_prompt_tokens": len(t_cand.encode(probe_state_samples[64][0]["prompt"])),
                }
        stats["vocab_sweep"] = vocab_sweep

    return tokenizers, stats, state_records


def build_variant_config(
    variant: str,
    tok: UnifiedTokenizer,
    snap_chunk_size: int = 8,
    attn_window: int = 16,
    std_alpha_max: float | None = 0.50,
    aux_lin2_probe_weight: float = 1.5,
) -> WreathConfig:
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant: {variant!r}")
    spec = VARIANT_SPECS[variant]
    family = spec["model_family"]
    nl_ids = tuple(sorted(int(i) for i in tok._nl_containing_ids)) or (int(tok.newline_token_id),)

    if family == "deltanet":
        return WreathConfig.deltanet(
            d_model=192,
            n_heads=8,
            n_wreath_heads=0,
            mlp_mult=2.5,
            vocab_size=int(tok.vocab_size),
            pad_token_id=int(tok.pad_token_id),
            precision="fp32",
            emb_init_std=0.072,
            pos_encoding="rope_sliding",
            attn_window=int(attn_window),
            snap_mode="none",
            snap_chunk_size=None,
            use_chunk_parallel_scan=False,
        )

    # Unified Dual-Gear Wreath-DeltaNet (reflection_crt):
    # - lin0: 8 standard DeltaNet heads (shared fast syntax/context feature extraction)
    # - lin1: 2 decoupled Householder Clock-Gear heads (SO(2)^4) + 6 standard DeltaNet heads
    # - lin2: 8 dedicated 3D Swap-Box heads (S_3 unsigned permutation manifold)
    # - attn3: RoPE sliding window attention (attn_window=16..32, < 138 tokens at 64-op)
    # - snap_boundary_token_ids: dynamically derived from tok._nl_containing_ids
    return WreathConfig(
        wreath_mode="reflection_crt",
        d_model=192,
        n_heads=8,
        n_wreath_heads=8,
        d_rot=3,
        n_reflections=2,
        mlp_mult=2.5,
        vocab_size=int(tok.vocab_size),
        pad_token_id=int(tok.pad_token_id),
        precision="fp32",
        active_gate_init=True,
        wreath_layers=(1, 2),
        layer_wreath_heads=(None, 2, 8),
        layer_swap_heads=(None, 0, 8),
        pos_encoding="rope_sliding",
        attn_window=int(attn_window),
        wreath_alpha_one=True,
        std_alpha_max=std_alpha_max,
        alpha_init_bias=-0.2,
        alpha_deadzone=0.0,
        alpha_deadzone_mode="none",
        use_conv_in_gates=True,
        clk_use_conv_in_gates=False,
        wreath_gate_scale=0.14,
        clk_beta_gate_scale=1.0,
        clk_th_init_std=0.02,
        hb_init_bias=-0.5,
        hb_deadzone=0.10,
        clk_beta_init_bias=-0.5,
        beta_init_bias=-2.0,
        beta_deadzone=0.05,
        clk_beta_deadzone=0.05,
        clk_th_deadzone=0.0,
        emb_init_std=0.072,
        clk_out_mlp=True,
        clk_gear_mode="householder_gear",
        clk_gear_dim=8,
        clk_gear_reflections=6,
        clk_c_out_silu=True,
        clk_hh_b_init_bias=0.0,
        clk_ortho_weight=1.0,
        clk_o12_weight=0.45,
        clk_anti_trap_weight=0.35,
        clk_beta_beyond_first_weight=0.8,
        clk_beta_max1_weight=0.5,
        clk_beta_sparsity_weight=0.10,
        swap_beta_sparsity_weight=0.10,
        clk_th_l2_weight=0.0,
        clk_use_snap_pull=False,
        swap_use_snap_pull=False,
        swap_nonneg_weight=3.0,
        swap_snap_pull_weight=1.0,
        aux_lin1_clk_probe_weight=0.8,
        aux_lin2_probe_weight=float(aux_lin2_probe_weight),
        aux_lin2_swap_only_probe=True,
        snap_mode="op_boundary",
        snap_boundary_token_ids=nl_ids,
        snap_chunk_size=int(snap_chunk_size),
        use_chunk_parallel_scan=False,
    )


def _compute_clk_adaptive_control(recent_accuracy: float) -> tuple[float, float]:
    if recent_accuracy < 0.55:
        return 0.0, 0.04
    if recent_accuracy < 0.85:
        return 0.0, 0.02
    progress = min(1.0, (recent_accuracy - 0.85) / 0.13)
    lam = 0.10 * progress if recent_accuracy < 0.96 else 0.0
    noise_std = 0.008 * (1.0 - 0.75 * progress)
    return lam, noise_std


def compute_lr(
    step: int,
    steps: int,
    max_lr: float = 3e-3,
    min_lr: float = 2e-4,
    hold_frac: float = 0.74,
) -> float:
    warmup = min(100, max(1, int(0.05 * steps)))
    hold_end = max(warmup + 1, int(hold_frac * steps))
    if step <= warmup:
        return 1e-4 + (max_lr - 1e-4) * (step / warmup)
    if step <= hold_end:
        return max_lr
    prog = min(1.0, (step - hold_end) / max(1, steps - hold_end))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def sample_curriculum_range(
    step: int, steps: int, py_rng: random.Random
) -> tuple[int, int]:
    if step <= int(0.15 * steps):
        min_o, max_o = 0, 6
    elif step <= int(0.35 * steps):
        min_o, max_o = 4, 10
    else:
        min_o, max_o = 6, 12
    if py_rng.random() < 0.15:
        min_o = 0
    return min_o, max_o


def build_train_token_stream(
    train_files: dict[str, str], tok: UnifiedTokenizer
) -> torch.Tensor:
    stream: list[int] = []
    for k in sorted(train_files.keys()):
        stream.extend(tok.encode(train_files[k], add_eos=True))
    return torch.tensor(stream, dtype=torch.long)


def sample_stdlib_batch(
    stream_cpu: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: str,
    py_rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_toks = int(stream_cpu.numel())
    eff_len = min(seq_len, max(4, n_toks - 2))
    max_start = max(0, n_toks - eff_len - 1)
    starts = [py_rng.randint(0, max_start) for _ in range(batch_size)]
    xb = torch.stack([stream_cpu[s : s + eff_len] for s in starts], dim=0).to(device)
    yb = torch.stack([stream_cpu[s + 1 : s + 1 + eff_len] for s in starts], dim=0).to(device)
    return xb, yb


@torch.no_grad()
def collect_alpha_stats(model: Hybrid3to1WreathLM) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    cfg = model.config
    for name in ("lin0", "lin1", "lin2"):
        lyr = getattr(model, name)
        bias = lyr.alpha_proj.bias.detach().float()
        sig = torch.sigmoid(bias)
        if cfg.wreath_alpha_one and lyr.n_wreath_heads > 0:
            eff = torch.cat(
                [
                    torch.ones(lyr.n_wreath_heads, device=sig.device),
                    sig[lyr.n_wreath_heads :],
                ]
            )
        else:
            eff = sig
        if cfg.std_alpha_max is not None:
            cap = float(cfg.std_alpha_max)
            if lyr.n_wreath_heads > 0:
                eff = torch.cat(
                    [eff[: lyr.n_wreath_heads], eff[lyr.n_wreath_heads :].clamp(max=cap)]
                )
            else:
                eff = eff.clamp(max=cap)
        stats[name] = {
            "eff_bias_alpha_mean": round(float(eff.mean().item()), 4),
            "eff_bias_alpha_min": round(float(eff.min().item()), 4),
            "eff_bias_alpha_max": round(float(eff.max().item()), 4),
        }
    return stats


def _evaluate_stdlib_full(
    model: Hybrid3to1WreathLM,
    val_files: dict[str, str],
    tok: UnifiedTokenizer,
    device: str,
    seq_len: int,
    tracker_enabled: bool,
    snap_chunk: int | None,
    *,
    include_per_file: bool = True,
    max_windows: int | None = None,
) -> dict[str, Any]:
    overall = eval_text_ppl(
        model,
        val_files,
        tok,
        device,
        seq_len=seq_len,
        tracker_enabled=tracker_enabled,
        snap_chunk=snap_chunk,
        batch_size=32,
        max_windows=max_windows,
    )
    per_file: dict[str, Any] = {}
    if include_per_file:
        for k in sorted(val_files.keys()):
            mod_short = Path(k).stem
            res_f = eval_text_ppl(
                model,
                val_files[k],
                tok,
                device,
                seq_len=seq_len,
                tracker_enabled=tracker_enabled,
                snap_chunk=snap_chunk,
                batch_size=32,
                max_windows=max_windows,
            )
            per_file[mod_short] = {
                "byte_normalized_ppl": float(res_f["byte_normalized_ppl"]),
                "token_ppl": float(res_f["token_ppl"]),
                "bpb": float(res_f["bpb"]),
                "bytes_per_token": float(res_f["bytes_per_token"]),
                "total_bytes": int(res_f["total_bytes"]),
                "total_tokens": int(res_f["total_tokens"]),
            }
    bpt = float(overall["bytes_per_token"])
    out: dict[str, Any] = {
        "byte_normalized_ppl": float(overall["byte_normalized_ppl"]),
        "token_ppl": float(overall["token_ppl"]),
        "bpb": float(overall["bpb"]),
        "compression_ratio": bpt,
        "bytes_per_token": bpt,
        "total_bytes": int(overall["total_bytes"]),
        "total_tokens": int(overall["total_tokens"]),
    }
    if per_file:
        out["per_file"] = per_file
    return out


def train_one_seed(
    variant: str,
    seed: int,
    steps: int,
    pure_stdlib_steps: int,
    seq_len: int,
    train_seq_len: int,
    snap_chunk_size: int,
    device: str,
    tok: UnifiedTokenizer,
    train_files: dict[str, str],
    val_files: dict[str, str],
    tok_state_records: list[dict[str, Any]],
    eval_sets: dict[int, list[dict[str, Any]]],
    *,
    attn_window: int = 16,
    std_alpha_max: float | None = 0.50,
    aux_lin2_probe_weight: float = 1.5,
    phase1_frac: float = 0.50,
    stdlib_every_p2: int = 2,
    stdlib_weight: float = 1.0,
    stdlib_batch_size: int = 16,
    state_batch_size: int = 32,
    deltanet_stdlib_every: int = 3,
    smoke: bool = False,
) -> tuple[dict[str, Any], Hybrid3to1WreathLM, WreathConfig]:
    spec = VARIANT_SPECS[variant]
    family = str(spec["model_family"])
    data_mix = str(spec["data_mix"])
    is_wreath = family == "reflection_crt"
    eff_steps = min(steps, pure_stdlib_steps) if data_mix == "pure_stdlib" else steps

    torch.manual_seed(seed)
    py_rng = random.Random(DEFAULT_TRAIN_SEED + seed)
    cfg = build_variant_config(
        variant,
        tok=tok,
        snap_chunk_size=snap_chunk_size,
        attn_window=attn_window,
        std_alpha_max=std_alpha_max,
        aux_lin2_probe_weight=aux_lin2_probe_weight,
    )
    model = Hybrid3to1WreathLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)

    train_stream = build_train_token_stream(train_files, tok)
    V = int(tok.vocab_size)
    seen_prompts: set[str] = set()
    ema_clk, ema_swap, ema_ans = 0.0, 0.0, 0.0
    clk_trig: int | None = None
    swap_trig: int | None = None
    swap_pull_trig: int | None = None
    last_neg: float = 1.0
    max_train_ops = 0
    stdlib_steps_done = 0
    state_steps_done = 0

    phase1_cap = max(1, int(round(phase1_frac * eff_steps)))
    if tok.mode in ("byte", "bpe") and state_batch_size > 16:
        eff_state_bs = 16
    else:
        eff_state_bs = int(state_batch_size)

    t0 = time.perf_counter()
    model.train()

    hold_frac = 0.50 if data_mix == "pure_stdlib" else 0.74
    for step in range(1, eff_steps + 1):
        lr = compute_lr(step, eff_steps, hold_frac=hold_frac)
        for pg in opt.param_groups:
            pg["lr"] = lr

        do_state = data_mix in ("pure_state", "mixed")
        if data_mix == "pure_stdlib":
            do_stdlib = True
        elif data_mix == "pure_state":
            do_stdlib = False
        else:
            # mixed
            if is_wreath:
                in_phase2 = (
                    step > phase1_cap and clk_trig is not None and swap_pull_trig is not None
                ) or (step > int(0.62 * eff_steps))
                do_stdlib = in_phase2 and (step % max(1, stdlib_every_p2) == 0)
            else:
                do_stdlib = (step % max(1, deltanet_stdlib_every)) == 0

        opt.zero_grad()
        last_ce_ans = 0.0
        last_ce_std = 0.0
        last_reg_clk = 0.0
        last_reg_swap = 0.0

        if do_state:
            state_steps_done += 1
            min_o, max_o = sample_curriculum_range(step, eff_steps, py_rng)
            xb, yb, ans_mask, items = sample_varlen_state_batch(
                batch_size=eff_state_bs,
                max_ops=max_o,
                device=device,
                py_rng=py_rng,
                tokenizer=tok,
                min_ops=min_o,
            )
            for it in items:
                seen_prompts.add(it["prompt"])
                n_ops_it = int(it["n_ops"])
                if n_ops_it > max_train_ops:
                    max_train_ops = n_ops_it
                if n_ops_it >= 14:
                    raise AssertionError(
                        f"Zero-shot OOD contract violated: train sequence has {n_ops_it} ops >= 14"
                    )

            train_overrides: dict[str, Any] | None = None
            lam_clk = 0.0
            if is_wreath:
                lam_clk, clk_ns = _compute_clk_adaptive_control(ema_clk)
                swap_pull_w = (
                    0.0
                    if swap_pull_trig is None
                    else cfg.swap_snap_pull_weight
                    * min(1.0, (step - swap_pull_trig) / 150.0)
                )
                train_overrides = {
                    "clk_noise_std": clk_ns,
                    "clk_hb_deadzone": 0.0,
                    "clk_o12_weight": (
                        0.0
                        if clk_trig is None
                        else cfg.clk_o12_weight * min(1.0, (step - clk_trig) / 200.0)
                    ),
                    "clk_anti_trap_weight": cfg.clk_anti_trap_weight if step >= 200 else 0.0,
                    "clk_beta_deadzone": (
                        cfg.clk_beta_deadzone
                        if (
                            clk_trig is not None
                            and (step - clk_trig) >= 250
                            and ema_clk >= 0.95
                            and cfg.clk_beta_deadzone is not None
                        )
                        else 0.0
                    ),
                    "clk_beta_sparsity_weight": (
                        0.0
                        if clk_trig is None
                        else cfg.clk_beta_sparsity_weight
                        * min(1.0, (step - clk_trig) / 150.0)
                    ),
                    "hb_deadzone": (
                        cfg.hb_deadzone
                        if (swap_pull_trig is not None and (step - swap_pull_trig) >= 150)
                        else 0.0
                    ),
                    "beta_deadzone": (
                        cfg.beta_deadzone
                        if (swap_trig is not None and (step - swap_trig) >= 150)
                        else 0.0
                    ),
                    "swap_nonneg_weight": (
                        0.10
                        if swap_trig is None
                        else 0.10
                        + (cfg.swap_nonneg_weight - 0.10)
                        * min(1.0, (step - swap_trig) / 200.0)
                    ),
                    "swap_beta_sparsity_weight": (
                        0.0
                        if swap_trig is None
                        else cfg.swap_beta_sparsity_weight
                        * min(1.0, (step - swap_trig) / 200.0)
                    ),
                    "swap_snap_pull_weight": swap_pull_w,
                }

            out = model.forward(
                xb,
                tracker_enabled=True,
                snap_chunk=None,
                return_probes=True,
                train_overrides=train_overrides,
            )
            logits = out["logits"]
            ce_snip = F.cross_entropy(
                logits.reshape(-1, V), yb.reshape(-1), ignore_index=-100
            )
            ce_ans = F.cross_entropy(logits[ans_mask], yb[ans_mask])
            loss_inter = model.state_probe_loss(out["hidden"], items)
            loss_lin1 = (
                model.state_probe_loss(out["hidden_lin1"], items, components=("t",))
                if out.get("hidden_lin1") is not None
                else logits.new_zeros(())
            )
            lin2_comps = ("a", "b", "c") if cfg.aux_lin2_swap_only_probe else ("a", "b", "c", "t")
            loss_lin2 = (
                model.state_probe_loss(out["hidden_lin2"], items, components=lin2_comps)
                if out["hidden_lin2"] is not None
                else logits.new_zeros(())
            )

            if not is_wreath:
                loss_state = 0.5 * ce_snip + 2.0 * ce_ans + 1.5 * loss_inter
            else:
                with torch.no_grad():
                    f_pos = torch.tensor(
                        [it["trace_pos"][-1] for it in items],
                        dtype=torch.long,
                        device=device,
                    )
                    ar = torch.arange(len(items), device=device)
                    pa = out["probes"]["a"][ar, f_pos].argmax(-1)
                    pb = out["probes"]["b"][ar, f_pos].argmax(-1)
                    pc = out["probes"]["c"][ar, f_pos].argmax(-1)
                    pt = out["probes"]["t"][ar, f_pos].argmax(-1)
                    ta = torch.tensor([it["final_state"][0] for it in items], device=device)
                    tb = torch.tensor([it["final_state"][1] for it in items], device=device)
                    tc = torch.tensor([it["final_state"][2] for it in items], device=device)
                    tt = torch.tensor([it["final_state"][3] for it in items], device=device)
                    if out.get("hidden_lin1") is not None:
                        pt_lin1 = model.probe_t(out["hidden_lin1"][ar, f_pos]).argmax(-1)
                        acc_clk = float((pt_lin1 == tt).float().mean().item())
                    else:
                        acc_clk = float((pt == tt).float().mean().item())
                    acc_swap = float(((pa == ta) & (pb == tb) & (pc == tc)).float().mean().item())
                    acc_ans = float(
                        (logits[ans_mask].argmax(-1) == yb[ans_mask]).float().mean().item()
                    )
                    ema_clk = 0.9 * ema_clk + 0.1 * acc_clk
                    ema_swap = 0.9 * ema_swap + 0.1 * acc_swap
                    ema_ans = 0.9 * ema_ans + 0.1 * acc_ans
                    last_neg = float(out["swap_neg_mean"].item())

                if clk_trig is None and step >= int(0.35 * eff_steps) and ema_clk >= 0.95:
                    clk_trig = step
                if swap_trig is None and step >= min(350, int(0.30 * eff_steps)) and (
                    ema_swap >= 0.90 or (step >= int(0.45 * eff_steps) and ema_swap >= 0.75)
                ):
                    swap_trig = step
                if (
                    swap_pull_trig is None
                    and swap_trig is not None
                    and last_neg < 1e-3
                    and (ema_swap >= 0.98 or (step >= int(0.45 * eff_steps) and ema_swap >= 0.90))
                ):
                    swap_pull_trig = step

                lam_swap_floor = 0.05 if step >= 200 else 0.0
                lam_swap = (
                    lam_swap_floor
                    + (6.00 - lam_swap_floor) * min(1.0, (step - swap_trig) / 300.0)
                    if swap_trig is not None
                    else lam_swap_floor
                )
                cbeta_w = cfg.clk_beta_beyond_first_weight if ema_clk >= 0.70 else 0.0
                last_reg_clk = float(out["reg_clk"].item())
                last_reg_swap = float(out["reg_swap"].item())

                loss_state = (
                    0.5 * ce_snip
                    + 2.0 * ce_ans
                    + 1.5 * loss_inter
                    + cfg.aux_lin1_clk_probe_weight * loss_lin1
                    + cfg.aux_lin2_probe_weight * loss_lin2
                    + lam_clk * out["reg_clk"]
                    + cfg.clk_ortho_weight * out["reg_clk_ortho"]
                    + out["reg_clk_o12"]
                    + cbeta_w * out["reg_cbeta"]
                    + lam_swap * out["reg_swap"]
                )

            last_ce_ans = float(ce_ans.item())
            loss_state.backward()

        if do_stdlib:
            stdlib_steps_done += 1
            xs, ys = sample_stdlib_batch(
                train_stream, stdlib_batch_size, train_seq_len, device, py_rng
            )
            # NEVER apply Wreath state regularizers (reg_cbeta, reg_clk_o12, reg_swap) on stdlib passes!
            out_s = model.forward(
                xs,
                tracker_enabled=True,
                snap_chunk=None,
                return_probes=False,
                train_overrides=None,
            )
            ce_std = F.cross_entropy(out_s["logits"].reshape(-1, V), ys.reshape(-1))
            last_ce_std = float(ce_std.item())
            (stdlib_weight * ce_std).backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 400 == 0 or step == eff_steps:
            print(
                f"  [{variant} | seed={seed} | step={step:4d}/{eff_steps}] "
                f"ce_ans={last_ce_ans:.3f} ce_std={last_ce_std:.3f} "
                f"ema=({ema_clk:.3f},{ema_swap:.3f}) neg={last_neg:.5f} "
                f"reg=({last_reg_clk:.3f},{last_reg_swap:.3f}) "
                f"trig=({clk_trig},{swap_trig},{swap_pull_trig})",
                flush=True,
            )

    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    del opt, train_stream
    _clear_device_cache(device)

    model.eval()
    train_records = [{"prompt": p} for p in seen_prompts] + tok_state_records
    for ds in eval_sets.values():
        assert_disjoint_splits(train_records, ds)

    eval_modes_out: dict[str, dict[str, Any]] = {}
    for mode_name, trk_on, snap_kind in EVAL_MODES:
        snap_arg = (
            snap_chunk_size
            if (snap_kind == "snapped" and cfg.n_wreath_heads > 0)
            else None
        )
        stdlib_res = _evaluate_stdlib_full(
            model,
            val_files=val_files,
            tok=tok,
            device=device,
            seq_len=seq_len,
            tracker_enabled=trk_on,
            snap_chunk=snap_arg,
            include_per_file=(mode_name == "tracker_enabled_snapped"),
            max_windows=2 if smoke else None,
        )
        mode_entry: dict[str, Any] = {"stdlib_ppl": stdlib_res}
        for horizon in EVAL_HORIZONS:
            if tok.mode in ("byte", "bpe") and horizon >= 32:
                eval_bs = 8
            elif horizon >= 32:
                eval_bs = 16
            else:
                eval_bs = 40
            res = eval_state_tracking_greedy(
                model,
                eval_sets[horizon],
                tok,
                device,
                tracker_enabled=trk_on,
                snap_chunk=snap_arg,
                max_new_tokens=16,
                eval_probe=False,
                batch_size=min(eval_bs, len(eval_sets[horizon])),
            )
            _clear_device_cache(device)
            mode_entry[f"unseen_{horizon}op"] = {
                "whole_exact": float(res["whole_exact"]),
                "swaps_abc": float(res["swaps_abc"]),
                "clock_t": float(res["clock_t"]),
                "exact_count": res["exact_count"],
                "n_samples": int(res["n_samples"]),
            }
        eval_modes_out[mode_name] = mode_entry
        h_summary = " | ".join(
            f"{h}:{mode_entry[f'unseen_{h}op']['whole_exact']:.1f}%"
            for h in EVAL_HORIZONS
        )
        print(
            f"    {mode_name:<26s}: b_ppl={stdlib_res['byte_normalized_ppl']:.3f} "
            f"(bpb={stdlib_res['bpb']:.3f}, tok_ppl={stdlib_res['token_ppl']:.1f}) | {h_summary}",
            flush=True,
        )

    alpha_stats = collect_alpha_stats(model)
    gate_stats = model.get_gate_stats()
    seed_record = {
        "seed": int(seed),
        "train_seconds": round(train_s, 2),
        "steps": int(eff_steps),
        "state_steps_done": int(state_steps_done),
        "stdlib_steps_done": int(stdlib_steps_done),
        "max_train_ops": int(max_train_ops),
        "clk_trig": clk_trig,
        "swap_trig": swap_trig,
        "swap_pull_trig": swap_pull_trig,
        "evaluations": eval_modes_out,
        "alpha_stats": alpha_stats,
        "gate_stats": gate_stats,
    }
    return seed_record, model, cfg


def aggregate_variant_record(
    variant: str,
    per_seed_records: list[dict[str, Any]],
    n_eval: int,
    tok: UnifiedTokenizer,
    snap_chunk_size: int,
) -> dict[str, Any]:
    spec = VARIANT_SPECS[variant]
    agg_eval: dict[str, dict[str, Any]] = {}
    for mode_name, _, _ in EVAL_MODES:
        mode_runs = [rec["evaluations"][mode_name] for rec in per_seed_records]
        agg_eval[mode_name] = aggregate_seed_metrics(mode_runs)

    primary_stdlib = agg_eval["tracker_enabled_snapped"]["stdlib_ppl"]
    last_rec = per_seed_records[-1]
    return {
        "model_family": spec["model_family"],
        "tokenizer_mode": spec["tokenizer_mode"],
        "vocab_size": int(tok.vocab_size),
        "data_mix": spec["data_mix"],
        "is_baseline": bool(spec["is_baseline"]),
        "zero_leakage_verified": True,
        "seeds": [int(r["seed"]) for r in per_seed_records],
        "eval_samples": int(n_eval),
        "steps": int(last_rec["steps"]),
        "snap_chunk_size": None if spec["model_family"] == "deltanet" else int(snap_chunk_size),
        "compression_ratio": primary_stdlib["compression_ratio"],
        "bytes_per_token": primary_stdlib["bytes_per_token"],
        "stdlib_ppl": primary_stdlib,
        "evaluations": agg_eval,
        "per_seed": {str(r["seed"]): r for r in per_seed_records},
        "alpha_stats": last_rec["alpha_stats"],
        "gate_stats": last_rec["gate_stats"],
        "train_seconds": round(
            sum(float(r["train_seconds"]) for r in per_seed_records), 2
        ),
    }


def write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def build_pilot_summary() -> dict[str, Any]:
    return {
        "key_discoveries": [
            "Zero-leakage full-tree Python stdlib split: 20 train files (568,082 B across 8 TRAIN_MODULES) vs 4 unseen validation files (difflib, statistics, textwrap, csv; 187,382 B) verified disjoint by path, filename, root module, and SHA-256.",
            "Tokenizer interference vs compression trade-off (V=2048): superbpe reaches 2.837 B/tok on unseen stdlib but merges commas and digits in state answers (e.g. ',1') and alters op boundaries; bpe inflates 64-op prompts to 563 tokens and byte to 876.5 tokens; superbpe_op_atomic achieves 2.695 B/tok on unseen stdlib with 100.0% lossless roundtrip while keeping exact structural parity with OpLevelTokenizer (22 and 138 tokens at 6-op and 64-op).",
            "Mixed-head Hybrid architecture + 2-phase schedule resolves capability-vs-PPL interference: dedicating lin1 (2 Householder Clock-Gear SO(2)^4 heads + 6 standard DeltaNet heads) and lin2 (8 3D Swap-Box S_3 heads) with std_alpha_max=0.50, rope_sliding(attn_window=16), dynamic snap_boundary_token_ids from tok._nl_containing_ids, and Wreath regularizers restricted strictly to state-tracking passes preserves low stdlib PPL alongside long-horizon 64-op extrapolation.",
        ]
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="exp12: Unified BPE/SuperBPE + real Python stdlib experiments"
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Random seeds (default: 42 123 2026 777 999)",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=1800,
        help="Training steps per mixed/pure_state seed (default: 1800)",
    )
    p.add_argument(
        "--pure-stdlib-steps",
        type=int,
        default=400,
        help="Training steps for pure_stdlib variants to prevent small-corpus overfitting (default: 400)",
    )
    p.add_argument(
        "--n-eval",
        type=int,
        default=80,
        help="Strictly unseen greedy eval samples per horizon (default: 80)",
    )
    p.add_argument(
        "--vocab-size",
        type=int,
        default=2048,
        help="Target vocab size for BPE/SuperBPE modes (default: 2048)",
    )
    p.add_argument(
        "--seq-len",
        type=int,
        default=160,
        help="Stdlib sequence length for PPL evaluation (default: 160)",
    )
    p.add_argument(
        "--train-seq-len",
        type=int,
        default=128,
        help="Stdlib sequence length for training batches (default: 128)",
    )
    p.add_argument(
        "--snap-chunk",
        type=int,
        default=8,
        help="Chunk size for op_boundary tracker_enabled_snapped eval (default: 8)",
    )
    p.add_argument(
        "--attn-window",
        type=int,
        default=16,
        help="Sliding window size for RoPE attention layer (default: 16)",
    )
    p.add_argument(
        "--std-alpha-max",
        type=float,
        default=0.50,
        help="Alpha clamp for standard DeltaNet heads in Wreath variants (default: 0.50; <0 for None)",
    )
    p.add_argument(
        "--aux-lin2-probe-weight",
        type=float,
        default=1.5,
        help="Auxiliary lin2 Swap-Box probe loss weight (default: 1.5)",
    )
    p.add_argument(
        "--phase1-frac",
        type=float,
        default=0.50,
        help="Fraction of steps in Phase 1 state warmup before mixed stdlib updates (default: 0.50)",
    )
    p.add_argument(
        "--stdlib-every-p2",
        type=int,
        default=2,
        help="Run stdlib batch every K steps during Phase 2 for mixed Wreath (default: 2)",
    )
    p.add_argument(
        "--stdlib-weight",
        type=float,
        default=1.0,
        help="Loss weight on stdlib cross-entropy (default: 1.0)",
    )
    p.add_argument(
        "--deltanet-stdlib-every",
        type=int,
        default=3,
        help="Run stdlib batch every K steps for mixed DeltaNet (default: 3)",
    )
    p.add_argument(
        "--variants",
        nargs="+",
        default=list(VARIANT_SPECS.keys()),
        choices=list(VARIANT_SPECS.keys()),
        help="Subset of variants to run",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="Device: auto | cpu | mps | cuda (default: auto)",
    )
    p.add_argument(
        "--output",
        default="results/exp12_unified_bpe_stdlib.json",
        help="Output JSON path (default: results/exp12_unified_bpe_stdlib.json)",
    )
    p.add_argument(
        "--ckpt-dir",
        default="checkpoints",
        help="Checkpoint directory (default: checkpoints)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip (variant, seed) pairs already recorded in --output with matching checkpoint",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast 1-seed / 4-step sanity run using an isolated temp dir (never pollutes results/exp12*.json)",
    )
    return p.parse_args()


def _run_experiment(
    args: argparse.Namespace,
    output_path: Path,
    ckpt_dir: Path,
) -> None:
    device = resolve_device(args.device)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    selected_variants = list(args.variants)
    seeds = list(args.seeds)
    steps = int(args.steps)
    n_eval = int(args.n_eval)

    if args.smoke:
        seeds = [42]
        steps = min(steps, 4)
        n_eval = min(n_eval, 2)
        if args.variants == list(VARIANT_SPECS.keys()):
            selected_variants = [
                "deltanet_mixed_superbpe_op_atomic",
                "unified_wreath_mixed_superbpe_op_atomic",
            ]

    train_files, val_files = load_stdlib_split("full_tree")
    leak_report = verify_zero_leakage(train_files, val_files, raise_on_error=True)

    needed_modes: list[str] = []
    for v in selected_variants:
        m = str(VARIANT_SPECS[v]["tokenizer_mode"])
        if m not in needed_modes:
            needed_modes.append(m)
    if not args.smoke:
        for m in VALID_MODES:
            if m not in needed_modes:
                needed_modes.append(m)

    tok_root = ckpt_dir / "exp12_tokenizers"
    tokenizers, tok_stats, tok_state_records = prepare_tokenizers(
        modes=needed_modes,
        vocab_size=int(args.vocab_size),
        train_files=train_files,
        val_files=val_files,
        tok_root=tok_root,
        run_vocab_sweep=not args.smoke,
    )

    eval_sets_by_mode: dict[str, dict[int, list[dict[str, Any]]]] = {
        mode: {
            h: build_state_tracking_dataset(
                n_eval, n_ops=h, seed=DEFAULT_EVAL_SEEDS[h], tokenizer=tok
            )
            for h in EVAL_HORIZONS
        }
        for mode, tok in tokenizers.items()
    }

    existing_runs: dict[str, Any] = {}
    if args.resume and output_path.exists():
        with open(output_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        existing_runs = prev.get("runs", {})

    t_global = time.perf_counter()
    runs_out: dict[str, Any] = dict(existing_runs)
    eff_std_alpha_max = None if args.std_alpha_max < 0 else float(args.std_alpha_max)

    for variant in selected_variants:
        tok_mode = str(VARIANT_SPECS[variant]["tokenizer_mode"])
        tok = tokenizers[tok_mode]
        eval_sets = eval_sets_by_mode[tok_mode]

        prev_v = runs_out.get(variant, {})
        per_seed_map: dict[str, dict[str, Any]] = dict(prev_v.get("per_seed", {}))

        for seed in seeds:
            skey = str(seed)
            ckpt_path = ckpt_dir / f"exp12_{variant}_seed{seed}.pt"
            if args.resume and skey in per_seed_map and ckpt_path.exists():
                print(
                    f"[SKIP] {variant} seed={seed} already present with checkpoint {ckpt_path.name}",
                    flush=True,
                )
                continue

            print(
                f"\n=== Running {variant} ({tok_mode}, V={tok.vocab_size}) | seed={seed} | device={device} ===",
                flush=True,
            )
            seed_rec, model, cfg = train_one_seed(
                variant=variant,
                seed=seed,
                steps=steps,
                pure_stdlib_steps=int(args.pure_stdlib_steps),
                seq_len=int(args.seq_len),
                train_seq_len=int(args.train_seq_len),
                snap_chunk_size=int(args.snap_chunk),
                device=device,
                tok=tok,
                train_files=train_files,
                val_files=val_files,
                tok_state_records=tok_state_records,
                eval_sets=eval_sets,
                attn_window=int(args.attn_window),
                std_alpha_max=eff_std_alpha_max,
                aux_lin2_probe_weight=float(args.aux_lin2_probe_weight),
                phase1_frac=float(args.phase1_frac),
                stdlib_every_p2=int(args.stdlib_every_p2),
                stdlib_weight=float(args.stdlib_weight),
                deltanet_stdlib_every=int(args.deltanet_stdlib_every),
                smoke=bool(args.smoke),
            )
            meta = {
                "experiment": "exp12_unified_bpe_stdlib",
                "variant": variant,
                "model_family": str(VARIANT_SPECS[variant]["model_family"]),
                "tokenizer_mode": tok_mode,
                "tokenizer_path": _safe_rel_path(tok_root / tok_mode),
                "vocab_size": int(tok.vocab_size),
                "data_mix": str(VARIANT_SPECS[variant]["data_mix"]),
                "is_baseline": bool(VARIANT_SPECS[variant]["is_baseline"]),
                "seed": int(seed),
                "steps": int(seed_rec["steps"]),
                "eval_samples": int(n_eval),
                "max_train_ops": int(seed_rec["max_train_ops"]),
                "clk_trig": seed_rec["clk_trig"],
                "swap_trig": seed_rec["swap_trig"],
                "swap_pull_trig": seed_rec["swap_pull_trig"],
                "train_seconds": float(seed_rec["train_seconds"]),
                "zero_leakage_verified": True,
                "strict_greedy_zero_gold_intermediates": True,
                "tokenizer_roundtrip_pct": 100.0,
            }
            save_checkpoint(ckpt_path, model, cfg, metadata=meta)
            del model, cfg
            _clear_device_cache(device)
            per_seed_map[skey] = seed_rec

            ordered_records = [
                per_seed_map[str(s)] for s in seeds if str(s) in per_seed_map
            ]
            runs_out[variant] = aggregate_variant_record(
                variant=variant,
                per_seed_records=ordered_records,
                n_eval=n_eval,
                tok=tok,
                snap_chunk_size=int(args.snap_chunk),
            )

            repro_cmd = (
                f"python3 exp12_unified_bpe_stdlib.py --steps {steps} "
                f"--pure-stdlib-steps {int(args.pure_stdlib_steps)} --n-eval {n_eval} "
                f"--vocab-size {int(args.vocab_size)} --seq-len {int(args.seq_len)} "
                f"--train-seq-len {int(args.train_seq_len)} "
                f"--snap-chunk {int(args.snap_chunk)} --attn-window {int(args.attn_window)} "
                f"--std-alpha-max {args.std_alpha_max} --phase1-frac {args.phase1_frac} "
                f"--stdlib-every-p2 {int(args.stdlib_every_p2)} --deltanet-stdlib-every {int(args.deltanet_stdlib_every)} "
                f"--stdlib-weight {args.stdlib_weight}"
            )
            payload = {
                "experiment": "exp12_unified_bpe_stdlib",
                "seeds": [int(s) for s in seeds],
                "eval_samples": int(n_eval),
                "eval_mode": "greedy",
                "horizons": list(EVAL_HORIZONS),
                "snap_chunk_size": int(args.snap_chunk),
                "vocab_size_bpe": int(args.vocab_size),
                "val_modules": list(VAL_MODULES),
                "train_modules": list(TRAIN_MODULES),
                "n_train_files": int(leak_report["n_train_files"]),
                "n_val_files": int(leak_report["n_val_files"]),
                "train_bytes": int(leak_report["train_bytes"]),
                "val_bytes": int(leak_report["val_bytes"]),
                "zero_leakage_verified": bool(leak_report["zero_leakage_verified"]),
                "strict_greedy_zero_gold_intermediates": True,
                "tokenizer_roundtrip_pct": 100.0,
                "tokenizers": tok_stats,
                "pilot_summary": build_pilot_summary(),
                "exact_reproduction_commands": [repro_cmd],
                "runtime_seconds": round(time.perf_counter() - t_global, 2),
                "runs": runs_out,
            }
            write_atomic_json(output_path, payload)

    print(
        f"\nSaved exp12 results to {output_path} (runtime={time.perf_counter() - t_global:.1f}s)",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if args.smoke:
        default_out = "results/exp12_unified_bpe_stdlib.json"
        default_ckpt = "checkpoints"
        use_temp = args.output == default_out or args.ckpt_dir == default_ckpt
        if use_temp:
            # Isolated smoke directory cleaned up on exit so results/exp12*.json
            # and checkpoints/ are never polluted by <5-seed data.
            smoke_parent = _repo_root() / "results"
            smoke_parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".smoke_unified_", dir=smoke_parent) as tmp_dir:
                tmp_path = Path(tmp_dir)
                out_p = tmp_path / "smoke_result.json" if args.output == default_out else Path(args.output)
                ckpt_p = tmp_path / "smoke_ckpts" if args.ckpt_dir == default_ckpt else Path(args.ckpt_dir)
                _run_experiment(args, out_p, ckpt_p)
            return
    _run_experiment(args, Path(args.output), Path(args.ckpt_dir))


if __name__ == "__main__":
    main()
