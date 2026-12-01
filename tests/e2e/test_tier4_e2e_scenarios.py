"""Tier 4: End-to-End Acceptance Scenarios (16 tests covering R1-R5).

Validates persisted multi-seed `results/exp10..12*.json` and
`results/verification_summary.json` against pre-registered quantitative targets
in `PROJECT.md`, runs live `N=20` inference/ablation spot-checks on saved
`checkpoints/` models, invokes M3 safety tests, and audits `learning/`,
`LAB_NOTEBOOK.md`, zero-push git invariants, and repo-wide privacy.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    WREATH_PKG_DIR,
    dynamic_privacy_patterns,
    extract_metric_stat,
    find_result_jsons,
    generate_synthetic_samples,
    import_contract,
    iter_repo_text_files,
    load_json_strict,
    load_merged_result_json,
    run_git,
)

pytestmark = pytest.mark.tier4


# =====================================================================
# Schema Extraction Helpers (Strict: missing metrics raise AssertionError)
# =====================================================================


def _horizon_keys(n: int) -> tuple[str, ...]:
    return (
        f"{n}op",
        f"{n}_op",
        f"unseen_{n}op",
        f"unseen_{n}op_80",
        f"unseen_{n}_op",
        str(n),
    )


def _get_variant_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    for key in ("runs", "variants", "models", "experiments", "results"):
        val = data.get(key)
        if isinstance(val, dict) and val:
            return {k: v for k, v in val.items() if isinstance(v, dict)}
    raise AssertionError(f"Expected non-empty variant dict in JSON keys {list(data)}")


def _walk_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_dicts(v)


def _find_horizon_block(entry: dict[str, Any], horizon_keys: tuple[str, ...]) -> dict[str, Any]:
    for d in _walk_dicts(entry):
        for hk in horizon_keys:
            if hk in d and isinstance(d[hk], dict):
                return d[hk]
    raise AssertionError(f"Missing horizon block {horizon_keys!r} in variant entry keys {list(entry)}")


def _require_stat(block: dict[str, Any], metric_keys: tuple[str, ...]) -> float:
    val = extract_metric_stat(block, metric_keys)
    assert val is not None, f"Missing required metric among {metric_keys!r} in {list(block)}"
    return val


def _require_mean_std(block: dict[str, Any], metric_keys: tuple[str, ...]) -> tuple[float, float]:
    for k in metric_keys:
        if k in block and isinstance(block[k], dict):
            sub = block[k]
            assert "mean" in sub and "std" in sub, f"{k} missing mean/std: {list(sub)}"
            mean_v, std_v = float(sub["mean"]), float(sub["std"])
            assert math.isfinite(mean_v) and math.isfinite(std_v) and std_v >= 0.0
            if "min" in sub and "max" in sub:
                min_v, max_v = float(sub["min"]), float(sub["max"])
                assert min_v <= mean_v <= max_v
            return mean_v, std_v
        if f"{k}_mean" in block and f"{k}_std" in block:
            mean_v = float(block[f"{k}_mean"])
            std_v = float(block[f"{k}_std"])
            assert math.isfinite(mean_v) and math.isfinite(std_v) and std_v >= 0.0
            return mean_v, std_v
    sub_fg = block.get("final_greedy_generated")
    if isinstance(sub_fg, dict):
        return _require_mean_std(sub_fg, metric_keys)
    raise AssertionError(f"Missing multi-seed mean/std for {metric_keys!r} in {list(block)}")


def _require_mean_std_min_max(block: dict[str, Any], metric_keys: tuple[str, ...]) -> tuple[float, float]:
    for k in metric_keys:
        if k in block and isinstance(block[k], dict):
            sub = block[k]
            assert "mean" in sub and "std" in sub, f"{k} missing mean/std: {list(sub)}"
            assert "min" in sub and "max" in sub, f"{k} missing min/max: {list(sub)}"
            mean_v, std_v = float(sub["mean"]), float(sub["std"])
            min_v, max_v = float(sub["min"]), float(sub["max"])
            assert math.isfinite(mean_v) and math.isfinite(std_v)
            assert math.isfinite(min_v) and math.isfinite(max_v)
            assert min_v <= mean_v <= max_v
            assert std_v >= 0.0
            return mean_v, std_v
        if all(f"{k}_{stat}" in block for stat in ("mean", "std", "min", "max")):
            mean_v = float(block[f"{k}_mean"])
            std_v = float(block[f"{k}_std"])
            min_v = float(block[f"{k}_min"])
            max_v = float(block[f"{k}_max"])
            assert min_v <= mean_v <= max_v
            assert std_v >= 0.0
            return mean_v, std_v
    sub_fg = block.get("final_greedy_generated")
    if isinstance(sub_fg, dict):
        return _require_mean_std_min_max(sub_fg, metric_keys)
    raise AssertionError(f"Missing multi-seed mean/std/min/max for {metric_keys!r} in {list(block)}")


def _select_variants_by_precision(variants: dict[str, dict[str, Any]], precision_tag: str) -> list[tuple[str, dict[str, Any]]]:
    matches = []
    for name, entry in variants.items():
        prec = str(entry.get("precision", "")).lower()
        name_l = name.lower()
        if precision_tag in prec or precision_tag in name_l:
            if (
                "disabled" in name_l
                or "baseline" in name_l
                or "exp9d" in name_l
                or entry.get("is_baseline") is True
                or entry.get("wreath_mode") == "exp9d_baseline"
            ):
                continue
            matches.append((name, entry))
    return matches


def _extract_mode_horizon(entry: dict[str, Any], mode_candidates: tuple[str, ...], horizon_keys: tuple[str, ...]) -> dict[str, Any]:
    evals = entry.get("evaluations") or entry.get("ablations") or entry
    for mk in mode_candidates:
        if isinstance(evals, dict) and mk in evals and isinstance(evals[mk], dict):
            return _find_horizon_block(evals[mk], horizon_keys)
    for mk in mode_candidates:
        for d in _walk_dicts(entry):
            if mk in d and isinstance(d[mk], dict):
                try:
                    return _find_horizon_block(d[mk], horizon_keys)
                except AssertionError:
                    continue
    return _find_horizon_block(entry, horizon_keys)


_PASSING_STRINGS = {"pass", "passed", "ok", "clean", "true", "verified", "success"}
_FAILING_STRINGS = {"fail", "failed", "error", "leaked", "false", "broken", "invalid"}


def _has_nested_failure(obj: Any) -> bool:
    if isinstance(obj, dict):
        for bad_k in ("failed", "failures", "errors", "leaked", "violations"):
            if bad_k in obj:
                bv = obj[bad_k]
                if isinstance(bv, bool) and bv:
                    return True
                if isinstance(bv, (int, float)) and bv > 0:
                    return True
                if isinstance(bv, list) and len(bv) > 0:
                    return True
        for status_k in ("status", "passed", "ok", "clean", "pass", "verified"):
            if status_k in obj:
                sv = obj[status_k]
                if isinstance(sv, bool) and not sv:
                    return True
                if isinstance(sv, str) and sv.strip().lower() in _FAILING_STRINGS:
                    return True
                if status_k == "passed" and isinstance(sv, int) and not isinstance(sv, bool) and sv <= 0:
                    return True
        return any(_has_nested_failure(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_nested_failure(v) for v in obj)
    return False


def _is_passing_status(val: Any) -> bool:
    if isinstance(val, bool):
        return val is True
    if isinstance(val, str):
        return val.strip().lower() in _PASSING_STRINGS
    if isinstance(val, dict):
        if _has_nested_failure(val):
            return False
        status_results: list[bool] = []
        for status_k in ("status", "passed", "ok", "clean", "pass", "verified"):
            if status_k in val:
                sv = val[status_k]
                if isinstance(sv, bool):
                    status_results.append(sv is True)
                elif isinstance(sv, str):
                    sl = sv.strip().lower()
                    if sl in _FAILING_STRINGS:
                        return False
                    status_results.append(sl in _PASSING_STRINGS)
                elif status_k == "passed" and isinstance(sv, int) and not isinstance(sv, bool):
                    status_results.append(sv > 0)
                else:
                    status_results.append(False)
        if status_results:
            return all(status_results)
        if "failed" in val and "total" in val:
            return int(val["failed"]) == 0 and int(val["total"]) > 0
        # Check nested values if dict is a wrapper of subchecks
        if val and all(_is_passing_status(v) for v in val.values()):
            return True
        return False
    return False


# =====================================================================
# Scenario 1 & 2: R1 Root-Cause Ablations (exp10) & Long-Horizon Breakthroughs (exp11)
# =====================================================================


def test_r1_exp10_multi_seed_root_cause_ablation_coverage() -> None:
    """R1 (exp10): >= 3 distinct seeds, N >= 80 samples/horizon, explicit mean+std, isolates exp9d root causes."""
    data = load_merged_result_json("exp10")
    variants = _get_variant_map(data)
    assert len(variants) >= 4, f"Expected >= 4 ablation variants in exp10, got {len(variants)}"

    top_seeds = data.get("seeds")
    if top_seeds is not None:
        assert isinstance(top_seeds, list) and len(set(top_seeds)) >= 3, (
            f"exp10 top-level seeds must have >= 3 distinct entries, got {top_seeds!r}"
        )
    top_n = data.get("eval_samples") or data.get("n_eval") or data.get("n_samples")
    joined_names = " ".join(variants.keys()).lower()
    for defect_kw in ("hb", "clk", "alpha", "conv", "crt"):
        assert defect_kw in joined_names or defect_kw in str(data).lower(), (
            f"exp10 missing root-cause ablation axis {defect_kw!r}"
        )

    assert "greedy" in str(data).lower() or data.get("eval_mode", "").lower() == "greedy"
    for name, entry in variants.items():
        seeds = entry.get("seeds") if entry.get("seeds") is not None else top_seeds
        assert isinstance(seeds, list) and len(set(seeds)) >= 3, (
            f"{name} needs >= 3 distinct seeds, got {seeds!r}"
        )
        n_eval = entry.get("eval_samples") or entry.get("n_eval") or entry.get("n_samples") or top_n
        assert n_eval is not None and int(n_eval) >= 80, f"{name} needs N >= 80 eval samples, got {n_eval!r}"
        blk = _find_horizon_block(entry, _horizon_keys(14))
        mean_v, std_v = _require_mean_std(blk, ("whole_exact_pct", "whole_exact", "whole"))
        assert 0.0 <= mean_v <= 100.0 and std_v >= 0.0


def test_r1_exp11_multi_seed_protocol_and_honest_128op_probe() -> None:
    """R1 (exp11): >= 5 distinct seeds, N >= 80 samples, mean/std/min/max on EVERY breakthrough variant (fp32/bf16/fp8)."""
    data = load_merged_result_json("exp11")
    variants = _get_variant_map(data)
    top_seeds = data.get("seeds")
    top_n = data.get("eval_samples") or data.get("n_eval") or data.get("n_samples")
    if top_seeds is not None:
        assert isinstance(top_seeds, list) and len(set(top_seeds)) >= 5, (
            f"exp11 requires >= 5 distinct seeds, got {top_seeds}"
        )
    if top_n is not None:
        assert int(top_n) >= 80, f"exp11 requires N >= 80 samples/horizon, got {top_n}"

    all_breakthrough: list[tuple[str, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for prec in ("fp32", "bf16", "fp8"):
        matches = _select_variants_by_precision(variants, prec)
        assert matches, f"Missing {prec} breakthrough variant in exp11: {list(variants)}"
        for v_name, v_entry in matches:
            if v_name not in seen_names:
                seen_names.add(v_name)
                all_breakthrough.append((v_name, v_entry))

    for v_name, entry in all_breakthrough:
        seeds = entry.get("seeds") if entry.get("seeds") is not None else top_seeds
        assert isinstance(seeds, list) and len(set(seeds)) >= 5, (
            f"exp11 breakthrough variant {v_name!r} requires >= 5 distinct seeds, got {seeds!r}"
        )
        n_eval = entry.get("eval_samples") or entry.get("n_eval") or entry.get("n_samples") or top_n
        assert n_eval is not None and int(n_eval) >= 80, (
            f"exp11 breakthrough variant {v_name!r} requires N >= 80 samples/horizon, got {n_eval!r}"
        )
        for n in (6, 14, 32, 64, 128):
            blk = _extract_mode_horizon(
                entry,
                ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped"),
                _horizon_keys(n),
            )
            mean_v, std_v = _require_mean_std_min_max(blk, ("whole_exact_pct", "whole_exact"))
            assert 0.0 <= mean_v <= 100.0 and std_v >= 0.0


def test_r1_exp11_fp32_bf16_targets_6op_and_14op() -> None:
    """R1 (exp11): FP32 & BF16 hit >=98% (6-op) and >=95% whole / >=97% clock & swaps (14-op) with mean+std."""
    data = load_merged_result_json("exp11")
    variants = _get_variant_map(data)
    mode_cands = ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped")
    for prec in ("fp32", "bf16"):
        matches = _select_variants_by_precision(variants, prec)
        assert matches, f"Missing {prec} breakthrough variant in exp11"
        best_6 = max(
            _require_mean_std_min_max(
                _extract_mode_horizon(e, mode_cands, _horizon_keys(6)),
                ("whole_exact_pct", "whole_exact"),
            )[0]
            for _, e in matches
        )
        assert best_6 >= 98.0, f"{prec} 6-op whole_exact {best_6:.2f}% < 98.0%"

        best_14_blk = max(
            (_extract_mode_horizon(e, mode_cands, _horizon_keys(14)) for _, e in matches),
            key=lambda b: _require_mean_std_min_max(b, ("whole_exact_pct", "whole_exact"))[0],
        )
        assert _require_mean_std_min_max(best_14_blk, ("whole_exact_pct", "whole_exact"))[0] >= 95.0
        assert _require_mean_std(best_14_blk, ("clock_t_pct", "clock_t", "clock_pct"))[0] >= 97.0
        assert _require_mean_std(best_14_blk, ("swaps_abc_pct", "swaps_abc", "swaps_pct"))[0] >= 97.0


def test_r1_exp11_fp32_bf16_targets_32op_and_64op() -> None:
    """R1 (exp11): FP32 & BF16 hit >=90% whole (32-op) and >=80% whole / >=90% clock (64-op) with mean+std."""
    data = load_merged_result_json("exp11")
    variants = _get_variant_map(data)
    mode_cands = ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped")
    for prec in ("fp32", "bf16"):
        matches = _select_variants_by_precision(variants, prec)
        assert matches, f"Missing {prec} breakthrough variant in exp11"
        best_32_blk = max(
            (_extract_mode_horizon(e, mode_cands, _horizon_keys(32)) for _, e in matches),
            key=lambda b: _require_mean_std_min_max(b, ("whole_exact_pct", "whole_exact"))[0],
        )
        assert _require_mean_std_min_max(best_32_blk, ("whole_exact_pct", "whole_exact"))[0] >= 90.0
        assert _require_mean_std(best_32_blk, ("clock_t_pct", "clock_t", "clock_pct"))[0] >= 95.0
        assert _require_mean_std(best_32_blk, ("swaps_abc_pct", "swaps_abc", "swaps_pct"))[0] >= 93.0

        best_64_blk = max(
            (_extract_mode_horizon(e, mode_cands, _horizon_keys(64)) for _, e in matches),
            key=lambda b: _require_mean_std_min_max(b, ("whole_exact_pct", "whole_exact"))[0],
        )
        assert _require_mean_std_min_max(best_64_blk, ("whole_exact_pct", "whole_exact"))[0] >= 80.0
        assert _require_mean_std(best_64_blk, ("clock_t_pct", "clock_t", "clock_pct"))[0] >= 90.0


def test_r1_exp11_fp8_sim_targets_14_32_64op() -> None:
    """R1 (exp11): Simulated FP8 E4M3 hits >=90% (14-op), >=85% (32-op), >=75% (64-op) with mean+std."""
    data = load_merged_result_json("exp11")
    variants = _get_variant_map(data)
    matches = _select_variants_by_precision(variants, "fp8")
    assert matches, f"Missing fp8_sim breakthrough variant in exp11: {list(variants)}"
    mode_cands = ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped")

    targets = [
        (_horizon_keys(14), 90.0, 95.0),
        (_horizon_keys(32), 85.0, 90.0),
        (_horizon_keys(64), 75.0, 85.0),
    ]
    for h_keys, min_whole, min_clk in targets:
        best_blk = max(
            (_extract_mode_horizon(e, mode_cands, h_keys) for _, e in matches),
            key=lambda b: _require_mean_std_min_max(b, ("whole_exact_pct", "whole_exact"))[0],
        )
        assert _require_mean_std_min_max(best_blk, ("whole_exact_pct", "whole_exact"))[0] >= min_whole
        assert _require_mean_std(best_blk, ("clock_t_pct", "clock_t", "clock_pct"))[0] >= min_clk


def test_r1_exp11_same_checkpoint_tracker_ablation_50pp_gap() -> None:
    """R1/R3 (exp11): Same-checkpoint `tracker_enabled` exceeds `tracker_disabled` by >= +50 pp on 14-op and 32-op."""
    data = load_merged_result_json("exp11")
    variants = _get_variant_map(data)
    fp32_vars = _select_variants_by_precision(variants, "fp32") or list(variants.items())
    assert fp32_vars
    for h_keys in (_horizon_keys(14), _horizon_keys(32)):
        deltas = []
        for _, entry in fp32_vars:
            evals = entry.get("evaluations") or entry.get("ablations") or {}
            if not isinstance(evals, dict):
                continue
            on_mode = next(
                (evals[k] for k in ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped") if k in evals),
                None,
            )
            off_mode = evals.get("tracker_disabled")
            if isinstance(on_mode, dict) and isinstance(off_mode, dict):
                on_v = _require_stat(_find_horizon_block(on_mode, h_keys), ("whole_exact_pct", "whole_exact"))
                off_v = _require_stat(_find_horizon_block(off_mode, h_keys), ("whole_exact_pct", "whole_exact"))
                deltas.append(on_v - off_v)
        assert deltas, f"No same-checkpoint tracker_enabled vs tracker_disabled pair logged for {h_keys[0]}"
        assert max(deltas) >= 50.0, f"Max tracker ablation gap at {h_keys[0]} is {max(deltas):.2f} pp < 50.0 pp"


def _resolve_exp11_tokenizer(ckpt_path: Path, cfg_dict: Any, meta: Any, model: Any) -> Any:
    tok_dir = ckpt_path.parent / "tokenizer"
    if not tok_dir.exists():
        alt_dir = ckpt_path.with_name(ckpt_path.stem + "_tokenizer")
        if alt_dir.exists():
            tok_dir = alt_dir

    tok_path_raw = meta.get("tokenizer_path") if isinstance(meta, dict) else None
    resolved_tok_path: Path | None = None
    if tok_path_raw:
        tp = Path(str(tok_path_raw))
        if not tp.is_absolute():
            tp = REPO_ROOT / tp
        if tp.exists():
            resolved_tok_path = tp

    tok_mode = str(meta.get("tokenizer_mode", "")).lower() if isinstance(meta, dict) else ""
    vocab_size = int(
        (cfg_dict.get("vocab_size") if isinstance(cfg_dict, dict) else getattr(cfg_dict, "vocab_size", 0))
        or getattr(getattr(model, "config", None), "vocab_size", 0)
    )

    if tok_dir.exists():
        UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
        return UnifiedTokenizer.load(tok_dir)
    if resolved_tok_path is not None:
        UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
        return UnifiedTokenizer.load(resolved_tok_path)
    if tok_mode in ("op", "op_level", "oplevel") or (vocab_size == 23 and tok_mode == ""):
        OpLevelTokenizer = import_contract("wreath_v12.tasks", "OpLevelTokenizer")
        return OpLevelTokenizer()
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    fallback_mode = meta.get("tokenizer_mode", "byte") if isinstance(meta, dict) else "byte"
    return UnifiedTokenizer(mode=fallback_mode)


def test_r1_exp11_live_checkpoint_reproduces_greedy_and_ablations() -> None:
    """R1/R3: Load saved breakthrough `exp11` checkpoint from `checkpoints/` and run live N=20 greedy ablations."""
    ckpt_mod = import_contract("wreath_v12.checkpoint")
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    load_model_fn = getattr(ckpt_mod, "load_model_from_checkpoint", None)
    assert callable(load_model_fn), "wreath_v12.checkpoint must expose load_model_from_checkpoint"

    assert CHECKPOINTS_DIR.exists(), "Missing checkpoints/ directory"
    all_exp11 = sorted(
        p for p in CHECKPOINTS_DIR.rglob("*")
        if p.suffix in {".pt", ".safetensors"} and "exp11" in p.as_posix().lower()
    )
    assert all_exp11, "No saved exp11 checkpoint (.pt/.safetensors) found in checkpoints/"

    breakthrough = [
        p for p in all_exp11
        if not any(bad in p.name.lower() for bad in ("baseline", "exp9d", "deltanet", "disabled", "unsnapped"))
    ]
    candidates = sorted(
        breakthrough or all_exp11,
        key=lambda p: (
            0 if any(good in p.name.lower() for good in ("reflection", "crt", "wreath")) else 1,
            0 if "fp32" in p.name.lower() else (1 if "bf16" in p.name.lower() else 2),
            p.as_posix(),
        ),
    )

    failures: list[str] = []
    for ckpt_path in candidates:
        loaded = load_model_fn(ckpt_path, map_location="cpu")
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        model.eval()
        _, cfg_dict, meta = ckpt_mod.load_checkpoint(ckpt_path, map_location="cpu")
        tok = _resolve_exp11_tokenizer(ckpt_path, cfg_dict, meta, model)
        snap_sz = getattr(getattr(model, "config", None), "snap_chunk_size", None) or 8

        passed_all_horizons = True
        ckpt_msgs: list[str] = []
        for n_ops in (14, 32):
            samples = generate_synthetic_samples(n_samples=20, n_ops=n_ops, seed=9100 + n_ops)
            on_res = eval_greedy(model, samples, tok, torch.device("cpu"), tracker_enabled=True, snap_chunk=snap_sz)
            off_res = eval_greedy(model, samples, tok, torch.device("cpu"), tracker_enabled=False, snap_chunk=None)
            on_acc = _require_stat(on_res, ("whole_exact_pct", "whole_exact"))
            off_acc = _require_stat(off_res, ("whole_exact_pct", "whole_exact"))
            if on_acc - off_acc < 30.0:
                passed_all_horizons = False
                ckpt_msgs.append(f"{n_ops}-op: on={on_acc:.1f}%, off={off_acc:.1f}%")
        if passed_all_horizons:
            return
        failures.append(f"{ckpt_path.name} ({'; '.join(ckpt_msgs)})")

    raise AssertionError(f"Live exp11 checkpoint N=20 ablation failed across candidates: {failures}")


# =====================================================================
# Scenario 3: R2 Unified BPE/SuperBPE + Real Python Stdlib (exp12)
# =====================================================================


def test_r2_exp12_multi_seed_and_100pct_lossless_tokenizers() -> None:
    """R2 (exp12): >= 5 distinct seeds on every variant, all 4 VAL_MODULES, 100.0% lossless, explicit zero_leakage_verified."""
    data = load_merged_result_json("exp12")
    raw_str = str(data)
    for mod in VAL_MODULE_NAMES:
        assert mod in raw_str, f"Unseen validation module {mod!r} missing from exp12 JSON"

    variants = _get_variant_map(data)
    top_seeds = data.get("seeds")
    if top_seeds is not None:
        assert isinstance(top_seeds, list) and len(set(top_seeds)) >= 5, (
            f"exp12 requires >= 5 distinct seeds, got {top_seeds!r}"
        )

    # Verify 100% lossless tokenizer roundtrip recorded
    rt = data.get("tokenizer_roundtrip_pct")
    if rt is None:
        rt = data.get("roundtrip_pct")
    if rt is not None:
        assert float(rt) == pytest.approx(100.0)
    else:
        assert "100.0" in raw_str or "lossless" in raw_str.lower()

    # Verify explicit zero train/eval overlap recorded across all reported entries (never default missing key to True)
    leakage_vals: list[Any] = []
    for d in _walk_dicts(data):
        for k in ("zero_leakage_verified", "zero_leakage", "leakage_verified", "leakage_free"):
            if k in d:
                leakage_vals.append(d[k])
    assert leakage_vals and all(v is True for v in leakage_vals), (
        f"exp12 must explicitly verify zero_leakage_verified is True everywhere, got {leakage_vals!r}"
    )

    for v_name, entry in variants.items():
        seeds = entry.get("seeds") if entry.get("seeds") is not None else top_seeds
        assert isinstance(seeds, list) and len(set(seeds)) >= 5, (
            f"exp12 variant {v_name!r} requires >= 5 distinct seeds, got {seeds!r}"
        )


def test_r2_exp12_reports_byte_normalized_token_ppl_bpb_and_compression() -> None:
    """R2 (exp12): Reports byte-normalized PPL, token PPL, BPB, compression, and DeltaNet vs Wreath."""
    data = load_merged_result_json("exp12")
    variants = _get_variant_map(data)
    names_l = " ".join(variants.keys()).lower()
    assert "wreath" in names_l and "deltanet" in names_l
    assert "bpe" in names_l and "superbpe" in names_l

    for name, entry in variants.items():
        ppl_blk = None
        for d in _walk_dicts(entry):
            if "byte_normalized_ppl" in d and "token_ppl" in d:
                ppl_blk = d
                break
        assert ppl_blk is not None, f"{name} missing byte_normalized_ppl & token_ppl"
        b_ppl = _require_stat(ppl_blk, ("byte_normalized_ppl",))
        t_ppl = _require_stat(ppl_blk, ("token_ppl",))
        bpb = _require_stat(ppl_blk, ("bpb",))
        assert b_ppl > 1.0 and t_ppl > 1.0 and bpb > 0.0
        comp = extract_metric_stat(ppl_blk, ("compression_ratio", "bytes_per_token")) or extract_metric_stat(entry, ("compression_ratio", "bytes_per_token"))
        assert comp is not None and comp >= 1.0, f"{name} missing compression ratio (bytes/token)"


def test_r2_exp12_unseen_stdlib_ppl_bounds_and_simultaneous_state_tracking() -> None:
    """R2 (exp12): Unified Wreath-DeltaNet hits PPL<=10.50 (BPB<=3.39, <=+0.50 vs DeltaNet) + 6/14/32/64-op targets."""
    data = load_merged_result_json("exp12")
    variants = _get_variant_map(data)

    wreath_entries = [(n, e) for n, e in variants.items() if "wreath" in n.lower()]
    std_entries = [(n, e) for n, e in variants.items() if "wreath" not in n.lower() and "deltanet" in n.lower()]
    assert wreath_entries and std_entries

    def _get_b_ppl_and_bpb(e: dict[str, Any]) -> tuple[float, float]:
        for d in _walk_dicts(e):
            if "byte_normalized_ppl" in d and "bpb" in d:
                return _require_stat(d, ("byte_normalized_ppl",)), _require_stat(d, ("bpb",))
        raise AssertionError("Missing byte_normalized_ppl and bpb")

    best_std_ppl = min(_get_b_ppl_and_bpb(e)[0] for _, e in std_entries)
    mode_cands = ("tracker_enabled_snapped", "tracker_enabled_unsnapped", "tracker_enabled", "snapped")

    passing_unified = []
    for name, e in wreath_entries:
        b_ppl, bpb = _get_b_ppl_and_bpb(e)
        if b_ppl <= 10.50 and bpb <= 3.39 and (b_ppl - best_std_ppl) <= 0.50:
            s6 = _require_stat(_extract_mode_horizon(e, mode_cands, _horizon_keys(6)), ("whole_exact_pct", "whole_exact"))
            s14 = _require_stat(_extract_mode_horizon(e, mode_cands, _horizon_keys(14)), ("whole_exact_pct", "whole_exact"))
            s32 = _require_stat(_extract_mode_horizon(e, mode_cands, _horizon_keys(32)), ("whole_exact_pct", "whole_exact"))
            s64 = _require_stat(_extract_mode_horizon(e, mode_cands, _horizon_keys(64)), ("whole_exact_pct", "whole_exact"))
            if s6 >= 90.0 and s14 >= 80.0 and s32 >= 70.0 and s64 >= 50.0:
                passing_unified.append(name)

    assert passing_unified, "No Unified Wreath-DeltaNet config met simultaneous PPL <= 10.50 & 6/14/32/64-op targets"


def test_r2_exp12_live_checkpoint_reproduces_stdlib_ppl_and_greedy_state() -> None:
    """R2/R3: Load saved unified `exp12` checkpoint + tokenizer and run live unseen stdlib PPL & N=20 greedy state."""
    ckpt_mod = import_contract("wreath_v12.checkpoint")
    load_split = import_contract("wreath_v12.stdlib_corpus", "load_stdlib_split")
    eval_ppl = import_contract("wreath_v12.eval_utils", "eval_text_ppl")
    eval_greedy = import_contract("wreath_v12.eval_utils", "eval_state_tracking_greedy")
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    load_model_fn = getattr(ckpt_mod, "load_model_from_checkpoint", None)
    assert callable(load_model_fn)

    all_exp12 = sorted(
        p for p in CHECKPOINTS_DIR.rglob("*")
        if p.suffix in {".pt", ".safetensors"} and "exp12" in p.as_posix().lower()
    )
    assert all_exp12, "No saved exp12 checkpoint (.pt/.safetensors) found in checkpoints/"

    unified = [
        p for p in all_exp12
        if ("wreath" in p.name.lower() or "unified" in p.name.lower())
        and not any(bad in p.name.lower() for bad in ("pure_stdlib", "pure_state", "disabled"))
        and not ("deltanet" in p.name.lower() and "wreath" not in p.name.lower())
    ]
    candidates = unified or [
        p for p in all_exp12
        if not any(bad in p.name.lower() for bad in ("pure_stdlib", "pure_state", "disabled"))
    ] or all_exp12

    _, val_files = load_split("full_tree")
    val_excerpt = [next(iter(val_files.values()))[:8192]]
    samples = generate_synthetic_samples(n_samples=20, n_ops=6, seed=9206)

    failures: list[str] = []
    for ckpt_path in candidates:
        loaded = load_model_fn(ckpt_path, map_location="cpu")
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        model.eval()
        tok_dir = ckpt_path.parent / "tokenizer"
        if not tok_dir.exists():
            alt_dir = ckpt_path.with_name(ckpt_path.stem + "_tokenizer")
            if alt_dir.exists():
                tok_dir = alt_dir
        if tok_dir.exists():
            tok = UnifiedTokenizer.load(tok_dir)
        else:
            _, _, meta = ckpt_mod.load_checkpoint(ckpt_path, map_location="cpu")
            tok_path_raw = meta.get("tokenizer_path") if isinstance(meta, dict) else None
            assert tok_path_raw, f"exp12 checkpoint {ckpt_path.name} needs companion tokenizer"
            tp = Path(str(tok_path_raw))
            if not tp.is_absolute():
                tp = REPO_ROOT / tp
            assert tp.exists(), f"exp12 tokenizer path does not exist: {tp}"
            tok = UnifiedTokenizer.load(tp)

        ppl_res = eval_ppl(model, val_excerpt, tok, torch.device("cpu"), seq_len=160)
        b_ppl = float(ppl_res["byte_normalized_ppl"])
        st_res = eval_greedy(model, samples, tok, torch.device("cpu"), tracker_enabled=True)
        acc = _require_stat(st_res, ("whole_exact_pct", "whole_exact"))
        if math.isfinite(b_ppl) and b_ppl <= 12.0 and acc >= 70.0:
            return
        failures.append(f"{ckpt_path.name} (b_ppl={b_ppl:.2f}, 6op={acc:.1f}%)")

    raise AssertionError(f"Live exp12 unified checkpoint failed targets across candidates: {failures}")


# =====================================================================
# Scenario 4: R3 Verification Summary, Reproducibility & M3 Test Suite
# =====================================================================


def test_r3_verification_summary_all_checks_and_repro_commands() -> None:
    """R3: `results/verification_summary.json` logs actual passing check statuses & valid CLI repro commands."""
    summary_path = RESULTS_DIR / "verification_summary.json"
    assert summary_path.exists(), "Missing results/verification_summary.json"
    summary = load_json_strict(summary_path)

    for top_k in ("all_passed", "overall_status", "status"):
        if top_k in summary:
            assert _is_passing_status(summary[top_k]), (
                f"verification_summary.json {top_k}={summary[top_k]!r} is not passing"
            )

    # Search checks container or nested dicts for every required check keyword and verify passing status
    check_containers = [
        c for c in (summary.get("checks"), summary.get("results"), summary.get("verifications"), summary)
        if isinstance(c, dict)
    ]
    for check_kw in ("smoke", "gradient", "greedy", "ablation", "leakage", "privacy"):
        matched_vals: list[Any] = []
        for container in check_containers:
            for k, v in container.items():
                if check_kw in str(k).lower():
                    matched_vals.append(v)
        if not matched_vals:
            for d in _walk_dicts(summary):
                for k, v in d.items():
                    if check_kw in str(k).lower():
                        matched_vals.append(v)
                name_v = str(d.get("name", d.get("check", ""))).lower()
                if check_kw in name_v:
                    matched_vals.append(d)
        assert matched_vals, f"Missing {check_kw!r} verification check in verification_summary.json"
        assert all(_is_passing_status(v) for v in matched_vals), (
            f"Verification check {check_kw!r} is NOT passing in verification_summary.json: {matched_vals!r}"
        )

    # Confirm repro commands reference actual runnable exp10..12 scripts
    repro = summary.get("reproduction_commands") or summary.get("repro_commands") or summary.get("commands")
    assert repro, "Missing reproduction_commands in verification_summary.json"
    repro_str = str(repro)
    for script in ("exp10_decay_root_cause_ablations.py", "exp11_long_horizon_breakthroughs.py", "exp12_unified_bpe_stdlib.py"):
        assert script in repro_str and (REPO_ROOT / script).exists()


def test_r3_m3_safety_pytest_suite_passes() -> None:
    """R3: M3 `pytest tests --ignore=tests/e2e` executes and passes 100% with 0 skipped tests."""
    m3_files = sorted((REPO_ROOT / "tests").glob("test_*.py"))
    assert m3_files, "No M3 tests/test_*.py files found"
    env = dict(os.environ)
    env["WREATH_IN_E2E"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "--ignore=tests/e2e", "-q"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    output = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 0, f"M3 pytest failed:\n{output}"
    assert "skipped" not in output.lower(), f"M3 tests must not skip:\n{output}"


# =====================================================================
# Scenario 5: R4 Beginner Study Guides & Honest LAB_NOTEBOOK.md
# =====================================================================


def test_r4_learning_guides_and_honest_lab_notebook_complete() -> None:
    """R4: `learning/*.md` covers every `wreath_v12` module + concepts; `LAB_NOTEBOOK.md` v1.2 is honest."""
    assert LEARNING_DIR.exists(), "Missing learning/"
    md_files = sorted(LEARNING_DIR.glob("*.md"))
    assert md_files
    guides_txt = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
    guides_l = guides_txt.lower()

    # Every wreath_v12/*.py module (excluding __init__.py) should be explained
    assert WREATH_PKG_DIR.exists(), "Missing wreath_v12/"
    for py_file in sorted(WREATH_PKG_DIR.glob("*.py")):
        if py_file.name == "__init__.py":
            continue
        assert py_file.stem in guides_txt, f"Module {py_file.name} not taught in learning/*.md"

    for kw in ("[B, L, d]", "nn.Linear", "sigmoid", "clamp"):
        assert kw in guides_txt
    for kw in ("checkpoint", "greedy", "ablation", "leakage", "bpe", "superbpe"):
        assert kw in guides_l

    nb = LAB_NOTEBOOK_PATH.read_text(encoding="utf-8")
    v12_idx = nb.find("v1.2")
    assert v12_idx != -1, "Missing v1.2 section in LAB_NOTEBOOK.md"
    v12_txt = nb[v12_idx:].lower()
    for kw in ("exp10", "exp11", "exp12", "seed"):
        assert kw in v12_txt
    assert any(w in v12_txt for w in ("limitation", "negative", "mixed", "trade-off", "tradeoff"))


# =====================================================================
# Scenario 6: R5 Strictly Local Git Scope, Zero-Push & Full Privacy Audit
# =====================================================================


def test_r5_strictly_local_zero_push_and_full_privacy_audit() -> None:
    """R5: Local identity is `Manageriii`, `origin` unchanged/unpushed, and 0 privacy leaks across repo."""
    name = run_git(["config", "--local", "user.name"])
    email = run_git(["config", "--local", "user.email"])
    remotes = run_git(["remote", "-v"])
    assert name.stdout.strip() == EXPECTED_GIT_USER
    assert email.stdout.strip() == EXPECTED_GIT_EMAIL
    assert EXPECTED_REMOTE_URL in remotes.stdout
    assert {ln.split()[0] for ln in remotes.stdout.strip().splitlines() if ln.strip()} == {"origin"}

    # Ensure zero binary checkpoint files tracked in git
    ls_files = run_git(["ls-files"])
    assert not any(
        f.startswith("checkpoints/") or f.endswith((".pt", ".safetensors", ".npz", ".gguf"))
        for f in ls_files.stdout.splitlines()
    )

    pats = dynamic_privacy_patterns()
    for p in iter_repo_text_files(include_allowlist=True):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        rel = p.relative_to(REPO_ROOT).as_posix()
        assert not pats["home_path"].search(txt), f"Home path in {rel}"
        assert not pats["personal_email"].search(txt), f"Personal email in {rel}"
        assert not pats["phone"].search(txt), f"Phone number in {rel}"

    for p in iter_repo_text_files(include_allowlist=False):
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel == "LAB_NOTEBOOK.md":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            idx = txt.find("v1.2")
            txt = txt[idx:] if idx != -1 else ""
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not pats["personal_id_or_loc"].search(txt), f"Personal name/location in v1.2 file {rel}"


def test_all_r1_to_r5_deliverables_present_on_disk() -> None:
    """R1-R5 completeness: All required v1.2 code, experiments, results, checkpoints, tests, and docs exist."""
    required_paths = [
        REPO_ROOT / "wreath_v12" / "__init__.py",
        REPO_ROOT / "wreath_v12" / "quantization.py",
        REPO_ROOT / "wreath_v12" / "wreath_layer.py",
        REPO_ROOT / "wreath_v12" / "model.py",
        REPO_ROOT / "wreath_v12" / "tasks.py",
        REPO_ROOT / "wreath_v12" / "eval_utils.py",
        REPO_ROOT / "wreath_v12" / "checkpoint.py",
        REPO_ROOT / "wreath_v12" / "tokenizer.py",
        REPO_ROOT / "wreath_v12" / "stdlib_corpus.py",
        REPO_ROOT / "exp10_decay_root_cause_ablations.py",
        REPO_ROOT / "exp11_long_horizon_breakthroughs.py",
        REPO_ROOT / "exp12_unified_bpe_stdlib.py",
        RESULTS_DIR / "verification_summary.json",
        CHECKPOINTS_DIR,
        LEARNING_DIR,
        LAB_NOTEBOOK_PATH,
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required_paths if not p.exists()]
    assert not missing, f"Missing required R1-R5 deliverables: {missing}"
    assert find_result_jsons("exp10"), "Missing results/exp10*.json"
    assert find_result_jsons("exp11"), "Missing results/exp11*.json"
    assert find_result_jsons("exp12"), "Missing results/exp12*.json"
