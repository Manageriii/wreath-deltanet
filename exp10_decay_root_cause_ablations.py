"""Experiment #10 (v1.2): Controlled Root-Cause Ablations for `exp9d` Horizon Decay.

Isolates the `exp9d` baselines (`DeltaNet`, `Wreath exp9d_baseline`) and all 7
Survey-1 architectural/training defects via an 18-variant multi-seed sweep
(`seeds = [42, 123, 2026]`, `N = 80` strictly unseen greedy sequences per
horizon: `6-op`, `14-op`, `32-op`), using `use_chunk_parallel_scan=False`
for exact STE gradients and optimal MPS `float32` throughput.

Reproduce full sweep:
    python3 exp10_decay_root_cause_ablations.py
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from wreath_v12 import (
    DEFAULT_EVAL_SEEDS,
    DEFAULT_TRAIN_SEED,
    VOCAB_SIZE,
    Hybrid3to1WreathLM,
    OpLevelTokenizer,
    WreathConfig,
    aggregate_seed_metrics,
    apply_alpha_gate,
    assert_disjoint_splits,
    build_state_tracking_dataset,
    eval_state_tracking_greedy,
    sample_varlen_state_batch,
)


DEFAULT_SEEDS = [42, 123, 2026]
DEFAULT_STEPS = 800
DEFAULT_BATCH_SIZE = 32
DEFAULT_N_EVAL = 80
DEFAULT_OUTPUT = "results/exp10_decay_root_cause_ablations.json"


@dataclass(frozen=True)
class VariantSpec:
    name: str
    base_mode: str
    overrides: dict[str, Any]
    reg_w_max: float
    ramp_start: float
    ramp_end: float
    defect_axis: str
    description: str
    is_baseline: bool = False
    full_eval_trajectory: bool = False
    eval_tracker_disabled: bool = False
    eval_snapped_c8: bool = True


def build_variant_specs() -> list[VariantSpec]:
    """Constructs the controlled 18-variant ablation matrix."""
    common = {
        "d_model": 192,
        "n_heads": 8,
        "d_rot": 4,
        "mlp_mult": 2.5,
        "vocab_size": VOCAB_SIZE,
        "active_gate_init": True,
        "enable_probes": True,
        "use_chunk_parallel_scan": False,
    }
    return [
        VariantSpec(
            name="A1_deltanet_inter",
            base_mode="deltanet",
            overrides={**common, "probe_loss_balancing": "per_item"},
            reg_w_max=0.0,
            ramp_start=0.60,
            ramp_end=1.00,
            defect_axis="baseline_deltanet",
            description="exp9d DeltaNet (8/8 standard heads, per_item probes)",
            is_baseline=True,
            full_eval_trajectory=True,
            eval_tracker_disabled=False,
            eval_snapped_c8=False,
        ),
        VariantSpec(
            name="A2_exp9d_baseline",
            base_mode="exp9d_baseline",
            overrides={**common},
            reg_w_max=0.01,
            ramp_start=0.60,
            ramp_end=1.00,
            defect_axis="baseline_exp9d",
            description="Exact exp9d Wreath baseline (all 7 defects active)",
            is_baseline=True,
            full_eval_trajectory=True,
            eval_tracker_disabled=True,
            eval_snapped_c8=True,
        ),
        VariantSpec(
            name="B3_add_hb_clk_alpha",
            base_mode="exp9d_baseline",
            overrides={
                **common,
                "n_reflections": 2,
                "bound_hb_by_gate": False,
                "max_clk_angle": 1.15 * math.pi,
                "bound_clk_by_gate": False,
                "alpha_deadzone": 0.05,
                "alpha_deadzone_mode": "upper",
            },
            reg_w_max=0.01,
            ramp_start=0.60,
            ramp_end=1.00,
            defect_axis="additive_hb_clk_alpha",
            description="exp9d_baseline + Defects 1+2+3 fixed (2-refl hb, 207deg clk, alpha upper deadzone)",
            is_baseline=False,
            full_eval_trajectory=False,
            eval_tracker_disabled=False,
            eval_snapped_c8=True,
        ),
        VariantSpec(
            name="B6_reflection_crt_full",
            base_mode="reflection_crt",
            overrides={**common},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="full_v12_reflection_crt",
            description="Full v1.2 reflection_crt fix (all 7 defects resolved)",
            is_baseline=False,
            full_eval_trajectory=True,
            eval_tracker_disabled=True,
            eval_snapped_c8=True,
        ),
        VariantSpec(
            name="C1_loo_hb_capped_1refl",
            base_mode="reflection_crt",
            overrides={**common, "n_reflections": 1, "bound_hb_by_gate": True},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect1_hb",
            description="LOO Defect 1: 1-reflection Householder capped by swap gate",
        ),
        VariantSpec(
            name="C2_loo_clk_capped_64deg",
            base_mode="reflection_crt",
            overrides={**common, "max_clk_angle": 0.5 * math.pi, "bound_clk_by_gate": True},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect2_clk",
            description="LOO Defect 2: clock span capped at 0.5*pi*tanh(gate)",
        ),
        VariantSpec(
            name="C3_loo_no_alpha_deadzone",
            base_mode="reflection_crt",
            overrides={**common, "alpha_deadzone": 0.0, "alpha_deadzone_mode": "none"},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect3a_alpha_decay",
            description="LOO Defect 3a: contractive alpha decay without upper dead-zone",
        ),
        VariantSpec(
            name="C3b_alpha_hard_one",
            base_mode="reflection_crt",
            overrides={**common, "wreath_alpha_one": True},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect3b_alpha_hard_one",
            description="Defect 3b contrast: hard-locked alpha=1.0 on Wreath heads",
        ),
        VariantSpec(
            name="C4_loo_conv_smear_tok_snap",
            base_mode="reflection_crt",
            overrides={
                **common,
                "use_conv_in_wreath": True,
                "use_conv_in_gates": True,
                "snap_mode": "token",
            },
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect4_conv_snap",
            description="LOO Defect 4: Conv1d(k=4) smearing in Wreath/gates + token-aligned snap",
        ),
        VariantSpec(
            name="C5_loo_dual_layer_wreath",
            base_mode="reflection_crt",
            overrides={**common, "alternating_layers": False},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect5_dual_layer",
            description="LOO Defect 5: Wreath heads active in both lin1 and lin2",
        ),
        VariantSpec(
            name="C6_loo_weak_reg_no_valley",
            base_mode="reflection_crt",
            overrides={
                **common,
                "use_ortho_valley": False,
                "use_addr_valley": False,
                "addr_deadzone": 0.0,
                "reg_mask_pad": False,
                "swap_reg_weight": 0.25,
            },
            reg_w_max=0.01,
            ramp_start=0.60,
            ramp_end=1.00,
            defect_axis="defect6b_weak_reg_valley",
            description="LOO Defect 6b: weak reg_w=0.01, no ortho/addr valley, unmasked PAD",
        ),
        VariantSpec(
            name="C7_loo_crt_m12_single_dial",
            base_mode="reflection_crt",
            overrides={**common, "clock_moduli": (12,)},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect6a_crt_single_dial",
            description="LOO Defect 6a: single Z_12 clock dial instead of Prime-Power CRT (4, 3)",
        ),
        VariantSpec(
            name="C8_loo_entangled_s_matrix",
            base_mode="reflection_crt",
            overrides={
                **common,
                "decoupled_clock_channel": False,
                "clock_state_mode": "entangled_s",
            },
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7a_entangled_s",
            description="LOO Defect 7a: entangled S-matrix instead of dedicated CRT dials",
        ),
        VariantSpec(
            name="D1_attn3_nope",
            base_mode="reflection_crt",
            overrides={**common, "pos_encoding": "nope"},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7b_attn3_nope",
            description="Defect 7b: NoPE in top attention layer attn3",
        ),
        VariantSpec(
            name="D2_attn3_alibi",
            base_mode="reflection_crt",
            overrides={**common, "pos_encoding": "alibi"},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7b_attn3_alibi",
            description="Defect 7b: ALiBi in top attention layer attn3",
        ),
        VariantSpec(
            name="D3_attn3_rope_scaled2",
            base_mode="reflection_crt",
            overrides={**common, "pos_encoding": "rope_scaled", "rope_scale": 2.0},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7b_attn3_rope_scaled",
            description="Defect 7b: 2x linear RoPE scaling in top attention layer attn3",
        ),
        VariantSpec(
            name="D4_probe_per_item",
            base_mode="reflection_crt",
            overrides={**common, "probe_loss_balancing": "per_item"},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7c_probe_per_item",
            description="Defect 7c: per-item uniform probe weighting",
        ),
        VariantSpec(
            name="D5_probe_final_weighted",
            base_mode="reflection_crt",
            overrides={**common, "probe_loss_balancing": "final_weighted"},
            reg_w_max=0.25,
            ramp_start=0.35,
            ramp_end=0.80,
            defect_axis="defect7c_probe_final_weighted",
            description="Defect 7c: 0.5 final + 0.5 intermediate probe weighting",
        ),
    ]


def compute_reg_weight(spec: VariantSpec, step: int, steps: int) -> float:
    if spec.reg_w_max <= 0.0:
        return 0.0
    span = max(1.0, (spec.ramp_end - spec.ramp_start) * float(steps))
    progress = min(1.0, max(0.0, (float(step) - spec.ramp_start * float(steps)) / span))
    return float(spec.reg_w_max) * progress


def flatten_gate_stats(gate_stats: dict[str, list[float]]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for k, vals in gate_stats.items():
        for idx, v in enumerate(vals):
            flat[f"{k}_h{idx}"] = float(v)
    return flat


@torch.no_grad()
def collect_alpha_and_reg_stats(
    model: Hybrid3to1WreathLM,
    samples: list[dict],
    tokenizer: OpLevelTokenizer,
    device: str,
) -> dict[str, float]:
    """Captures actual post-deadzone alpha values & reg_clk/reg_swap on a 16-item 14-op batch."""
    was_training = model.training
    model.eval()

    diag_items = samples[:16]
    prompt_ids_list = [it["prompt_ids"] for it in diag_items]
    max_len = max(len(p) for p in prompt_ids_list)
    pad_id = tokenizer.pad_token_id
    xb = torch.full((len(diag_items), max_len), pad_id, dtype=torch.long, device=device)
    for b, p in enumerate(prompt_ids_list):
        xb[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)
    valid_mask = xb != pad_id

    cfg = model.config
    captured_alphas: list[tuple[int, torch.Tensor]] = []
    handles = []

    for layer in (model.lin0, model.lin1, model.lin2):
        def _make_hook(lyr):
            def _hook(_mod, _inp, out_tensor):
                alpha = apply_alpha_gate(
                    out_tensor.detach(),
                    zone=cfg.alpha_deadzone,
                    mode=cfg.alpha_deadzone_mode,
                )
                W = lyr.n_wreath_heads
                if cfg.wreath_alpha_one and W > 0:
                    alpha = torch.cat(
                        [torch.ones_like(alpha[..., :W]), alpha[..., W:]], dim=-1
                    )
                captured_alphas.append((W, alpha))
            return _hook

        handles.append(layer.alpha_proj.register_forward_hook(_make_hook(layer)))

    try:
        out = model.forward(xb, tracker_enabled=True, snap_chunk=None)
    finally:
        for h in handles:
            h.remove()

    wreath_vals: list[torch.Tensor] = []
    std_vals: list[torch.Tensor] = []
    for W, alpha in captured_alphas:
        if W > 0:
            a_w = alpha[:, :, :W][valid_mask.unsqueeze(-1).expand_as(alpha[:, :, :W])]
            wreath_vals.append(a_w)
        if alpha.shape[-1] > W:
            a_s = alpha[:, :, W:][valid_mask.unsqueeze(-1).expand_as(alpha[:, :, W:])]
            std_vals.append(a_s)

    if wreath_vals:
        cat_w = torch.cat(wreath_vals, dim=0)
        alpha_wreath_mean = float(cat_w.mean().item())
        alpha_wreath_frac_exact_one = float((cat_w == 1.0).float().mean().item())
    else:
        alpha_wreath_mean = 0.0
        alpha_wreath_frac_exact_one = 0.0

    if std_vals:
        cat_s = torch.cat(std_vals, dim=0)
        alpha_std_mean = float(cat_s.mean().item())
    else:
        alpha_std_mean = 0.0

    final_reg_clk = float(out["reg_clk"].detach().item())
    final_reg_swap = float(out["reg_swap"].detach().item())

    if was_training:
        model.train()

    return {
        "alpha_wreath_mean": round(alpha_wreath_mean, 6),
        "alpha_wreath_frac_exact_one": round(alpha_wreath_frac_exact_one, 6),
        "alpha_std_mean": round(alpha_std_mean, 6),
        "final_reg_clk": round(final_reg_clk, 6),
        "final_reg_swap": round(final_reg_swap, 6),
    }


def _sync_device(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device.startswith("cuda"):
        torch.cuda.synchronize()


def run_single_seed(
    spec: VariantSpec,
    cfg: WreathConfig,
    seed: int,
    steps: int,
    batch_size: int,
    device: str,
    tok: OpLevelTokenizer,
    eval_u6: list[dict],
    eval_u14: list[dict],
    eval_u32: list[dict],
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    py_rng = random.Random(DEFAULT_TRAIN_SEED + seed)

    model = Hybrid3to1WreathLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, steps), eta_min=3e-4
    )

    seen_prompts: set[str] = set()
    t0 = time.perf_counter()
    model.train()

    last_metrics: dict[str, float] = {}
    for step in range(1, steps + 1):
        xb, yb, ans_mask, items = sample_varlen_state_batch(
            batch_size=batch_size,
            max_ops=6,
            device=device,
            py_rng=py_rng,
            tokenizer=tok,
            min_ops=0,
        )
        for it in items:
            seen_prompts.add(it["prompt"])

        out = model.forward(xb, tracker_enabled=True, snap_chunk=None)
        logits = out["logits"]

        ce_snip = F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100
        )
        ce_ans = F.cross_entropy(logits[ans_mask], yb[ans_mask])
        loss_inter = model.state_probe_loss(out["hidden"], items)
        reg_w = compute_reg_weight(spec, step, steps)
        loss = (
            0.5 * ce_snip
            + 2.0 * ce_ans
            + 1.5 * loss_inter
            + reg_w * out["reg_loss"]
        )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps:
            last_metrics = {
                "loss": round(float(loss.detach().item()), 5),
                "ce_snip": round(float(ce_snip.detach().item()), 5),
                "ce_ans": round(float(ce_ans.detach().item()), 5),
                "loss_inter": round(float(loss_inter.detach().item()), 5),
                "reg_loss": round(float(out["reg_loss"].detach().item()), 5),
                "reg_w_final": round(float(reg_w), 5),
            }

    _sync_device(device)
    train_sec = round(time.perf_counter() - t0, 2)

    train_prompt_records = [{"prompt": p} for p in seen_prompts]
    assert_disjoint_splits(train_prompt_records, eval_u6)
    assert_disjoint_splits(train_prompt_records, eval_u14)
    assert_disjoint_splits(train_prompt_records, eval_u32)

    gate_stats = model.get_gate_stats()
    gate_stats_flat = flatten_gate_stats(gate_stats)
    alpha_stats = collect_alpha_and_reg_stats(model, eval_u14, tok, device)

    eval_modes: list[tuple[str, bool, int | None, bool]] = [
        ("tracker_enabled_unsnapped", True, None, spec.full_eval_trajectory),
    ]
    if spec.eval_snapped_c8:
        eval_modes.append(
            ("tracker_enabled_snapped_C8", True, 8, spec.full_eval_trajectory)
        )
    if spec.eval_tracker_disabled:
        eval_modes.append(("tracker_disabled", False, None, False))

    evaluations: dict[str, Any] = {}
    for mode_name, trk_on, snap_c, full_traj in eval_modes:
        c6 = [0, 2, 4, 6] if full_traj else None
        c14 = [0, 4, 8, 12, 14] if full_traj else None
        c32 = [0, 8, 16, 24, 32] if full_traj else None
        evaluations[mode_name] = {
            "unseen_6op": eval_state_tracking_greedy(
                model,
                eval_u6,
                tok,
                device,
                tracker_enabled=trk_on,
                snap_chunk=snap_c,
                check_ops=c6,
                eval_probe=True,
                batch_size=None,
            ),
            "unseen_14op": eval_state_tracking_greedy(
                model,
                eval_u14,
                tok,
                device,
                tracker_enabled=trk_on,
                snap_chunk=snap_c,
                check_ops=c14,
                eval_probe=True,
                batch_size=None,
            ),
            "unseen_32op": eval_state_tracking_greedy(
                model,
                eval_u32,
                tok,
                device,
                tracker_enabled=trk_on,
                snap_chunk=snap_c,
                check_ops=c32,
                eval_probe=True,
                batch_size=None,
            ),
        }

    return {
        "seed": seed,
        "train_sec": train_sec,
        "final_train_metrics": last_metrics,
        "learned_gates": gate_stats,
        "learned_gates_flat": gate_stats_flat,
        "alpha_stats": alpha_stats,
        "evaluations": evaluations,
    }


def save_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    os.replace(tmp_path, path)


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def run_exp10(
    seeds: list[int],
    steps: int,
    n_eval: int,
    device_arg: str,
    output_path: str,
    variant_filter: list[str] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    device = resolve_device(device_arg)
    tok = OpLevelTokenizer()

    eval_u6 = build_state_tracking_dataset(
        n_eval, n_ops=6, seed=DEFAULT_EVAL_SEEDS[6], tokenizer=tok
    )
    eval_u14 = build_state_tracking_dataset(
        n_eval, n_ops=14, seed=DEFAULT_EVAL_SEEDS[14], tokenizer=tok
    )
    eval_u32 = build_state_tracking_dataset(
        n_eval, n_ops=32, seed=DEFAULT_EVAL_SEEDS[32], tokenizer=tok
    )

    all_specs = build_variant_specs()
    if variant_filter:
        spec_map = {s.name: s for s in all_specs}
        unknown = [v for v in variant_filter if v not in spec_map]
        if unknown:
            raise ValueError(
                f"Unknown variant(s): {unknown}. Available: {[s.name for s in all_specs]}"
            )
        specs = [spec_map[v] for v in variant_filter]
    else:
        specs = all_specs

    out_file = Path(output_path)
    existing_runs: dict[str, Any] = {}
    if resume and out_file.exists():
        with out_file.open("r", encoding="utf-8") as fh:
            prev = json.load(fh)
        if (
            prev.get("steps") == steps
            and prev.get("eval_samples") == n_eval
            and prev.get("seeds") == seeds
        ):
            existing_runs = dict(prev.get("runs", {}))

    results: dict[str, Any] = {
        "experiment": "exp10_decay_root_cause_ablations",
        "reproduction_command": "python3 exp10_decay_root_cause_ablations.py",
        "device": device,
        "steps": steps,
        "batch_size": DEFAULT_BATCH_SIZE,
        "train_n_ops_range": [0, 6],
        "seeds": list(seeds),
        "eval_samples": n_eval,
        "eval_mode": "greedy",
        "zero_leakage_verified": True,
        "runs": {},
    }

    sweep_t0 = time.perf_counter()
    print("=" * 100)
    print(
        f"EXPERIMENT #10 (v1.2): Root-Cause Ablations | device={device} | "
        f"variants={len(specs)} | seeds={seeds} | steps={steps} | n_eval={n_eval}"
    )
    print("=" * 100)

    for idx, spec in enumerate(specs, start=1):
        if spec.name in existing_runs:
            prev_entry = existing_runs[spec.name]
            if (
                prev_entry.get("seeds") == list(seeds)
                and prev_entry.get("eval_samples") == n_eval
                and len(prev_entry.get("per_seed", [])) == len(seeds)
            ):
                print(f"[{idx:2d}/{len(specs)}] Skipping completed {spec.name} (--resume)")
                results["runs"][spec.name] = prev_entry
                continue

        cfg = WreathConfig(wreath_mode=spec.base_mode, **spec.overrides)
        print(f"\n[{idx:2d}/{len(specs)}] Running {spec.name} ({spec.description})")

        per_seed: list[dict[str, Any]] = []
        for s in seeds:
            seed_res = run_single_seed(
                spec=spec,
                cfg=cfg,
                seed=s,
                steps=steps,
                batch_size=DEFAULT_BATCH_SIZE,
                device=device,
                tok=tok,
                eval_u6=eval_u6,
                eval_u14=eval_u14,
                eval_u32=eval_u32,
            )
            per_seed.append(seed_res)
            u_uns = seed_res["evaluations"]["tracker_enabled_unsnapped"]
            print(
                f"  seed={s:<4d} | {seed_res['train_sec']:6.2f}s | "
                f"U6={u_uns['unseen_6op']['whole_exact']:5.1f}% "
                f"U14={u_uns['unseen_14op']['whole_exact']:5.1f}% "
                f"U32={u_uns['unseen_32op']['whole_exact']:5.1f}% | "
                f"alpha_w={seed_res['alpha_stats']['alpha_wreath_mean']:.3f} "
                f"(==1: {seed_res['alpha_stats']['alpha_wreath_frac_exact_one']:.2f})"
            )

        agg_evals = aggregate_seed_metrics([r["evaluations"] for r in per_seed])
        agg_alpha = aggregate_seed_metrics([r["alpha_stats"] for r in per_seed])
        agg_gates = aggregate_seed_metrics([r["learned_gates_flat"] for r in per_seed])
        agg_train_sec = aggregate_seed_metrics([r["train_sec"] for r in per_seed])
        agg_train_metrics = aggregate_seed_metrics(
            [r["final_train_metrics"] for r in per_seed]
        )

        entry = {
            "variant": spec.name,
            "defect_axis": spec.defect_axis,
            "description": spec.description,
            "is_baseline": spec.is_baseline,
            "config": dataclasses.asdict(cfg),
            "reg_schedule": {
                "reg_w_max": spec.reg_w_max,
                "ramp_start_frac": spec.ramp_start,
                "ramp_end_frac": spec.ramp_end,
            },
            "seeds": list(seeds),
            "eval_samples": n_eval,
            "evaluations": agg_evals,
            "alpha_stats": agg_alpha,
            "learned_gates": agg_gates,
            "train_sec": agg_train_sec,
            "final_train_metrics": agg_train_metrics,
            "per_seed": per_seed,
        }
        results["runs"][spec.name] = entry
        results["elapsed_total_sec"] = round(time.perf_counter() - sweep_t0, 2)
        save_json_atomic(out_file, results)

        u14_m = agg_evals["tracker_enabled_unsnapped"]["unseen_14op"]["whole_exact"]
        u32_m = agg_evals["tracker_enabled_unsnapped"]["unseen_32op"]["whole_exact"]
        print(
            f"  => MEAN±STD (unsnapped): U14={u14_m['mean']:.2f}±{u14_m['std']:.2f}% | "
            f"U32={u32_m['mean']:.2f}±{u32_m['std']:.2f}% | saved {out_file}"
        )

    results["elapsed_total_sec"] = round(time.perf_counter() - sweep_t0, 2)
    save_json_atomic(out_file, results)
    print(f"\nCompleted {len(specs)} variants in {results['elapsed_total_sec']:.1f}s -> {out_file}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Experiment #10: Controlled Multi-Seed Root-Cause Ablations for exp9d Decay"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help="Random seeds to evaluate (default: 42 123 2026)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="Training steps per run (default: 800)",
    )
    parser.add_argument(
        "--n-eval",
        "--eval-samples",
        dest="n_eval",
        type=int,
        default=DEFAULT_N_EVAL,
        help="Number of unseen eval sequences per horizon (default: 80)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, mps, cuda, or cpu (default: auto)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help="Output JSON file path",
    )
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of variant names to run",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip variants already completed in --output with matching seeds/steps/n_eval",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_exp10(
        seeds=list(args.seeds),
        steps=int(args.steps),
        n_eval=int(args.n_eval),
        device_arg=str(args.device),
        output_path=str(args.output),
        variant_filter=args.variants,
        resume=bool(args.resume),
    )
