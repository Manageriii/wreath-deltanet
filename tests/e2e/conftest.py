"""Shared fixtures, lazy contract importers, and repo/privacy helpers for E2E Tiers 1-4.

All top-level imports are strictly stdlib, pytest, torch, numpy, and tokenizers so
`pytest --collect-only -q tests/e2e` succeeds cleanly even before M1-M4 modules exist.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import tokenizers  # noqa: F401 - required baseline dependency check
import torch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
LEARNING_DIR = REPO_ROOT / "learning"
WREATH_PKG_DIR = REPO_ROOT / "wreath_v12"
LAB_NOTEBOOK_PATH = REPO_ROOT / "LAB_NOTEBOOK.md"

TRAIN_MODULE_NAMES = (
    "argparse",
    "collections",
    "dataclasses",
    "functools",
    "json",
    "pathlib",
    "re",
    "urllib.parse",
)
VAL_MODULE_NAMES = ("difflib", "statistics", "textwrap", "csv")

EXPECTED_GIT_USER = "Manageriii"
EXPECTED_GIT_EMAIL = "333952706+Manageriii@users.noreply.github.com"
EXPECTED_REMOTE_URL = "https://github.com/Manageriii/wreath-deltanet.git"

# Pre-existing v1.1.0 archival citation/attribution files and pre-existing exp9* drafts.
PRIVACY_V110_ALLOWLIST = {
    "LICENSE",
    "README.md",
    ".zenodo.json",
    "PAPER_DRAFT.md",
    ".github/FUNDING.yml",
    "exp9_intermediate_state_feedback.py",
    "exp9d_varlen_nope_wreath.py",
}


def pytest_configure(config: pytest.Config) -> None:
    """Register custom tier markers without requiring a repo-root pytest.ini."""
    for name, desc in (
        ("tier1", "Tier 1: isolated feature contract tests"),
        ("tier2", "Tier 2: boundary, edge-case, and negative rejection tests"),
        ("tier3", "Tier 3: pairwise cross-feature runtime combinations"),
        ("tier4", "Tier 4: end-to-end R1-R5 acceptance scenarios"),
    ):
        config.addinivalue_line("markers", f"{name}: {desc}")


def import_contract(module_path: str, symbol: str | None = None) -> Any:
    """Lazily import a contracted module or symbol inside a test body."""
    mod = importlib.import_module(module_path)
    if symbol is None:
        return mod
    if not hasattr(mod, symbol):
        raise AttributeError(f"Contract symbol {symbol!r} missing from {module_path}")
    return getattr(mod, symbol)


def resolve_contract_callable(module_path: str, candidates: tuple[str, ...]) -> Callable[..., Any]:
    """Resolve one of the expected public callables from a contracted module."""
    mod = importlib.import_module(module_path)
    for name in candidates:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise AttributeError(
        f"None of expected callables {candidates!r} found in {module_path}"
    )


def get_test_device() -> torch.device:
    """Use CPU by default for tiny deterministic tests unless MPS is desired."""
    return torch.device("cpu")


def extract_logits(forward_out: Any) -> torch.Tensor:
    """Normalize Hybrid3to1WreathLM.forward return value (`dict | tuple | Tensor`)."""
    if isinstance(forward_out, dict):
        if "logits" not in forward_out:
            raise KeyError(f"forward dict missing 'logits' key; got {list(forward_out)}")
        return forward_out["logits"]
    if isinstance(forward_out, (tuple, list)):
        return forward_out[0]
    if isinstance(forward_out, torch.Tensor):
        return forward_out
    raise TypeError(f"Unexpected forward return type: {type(forward_out)!r}")


def extract_generated_tokens(
    out: torch.Tensor,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
) -> torch.Tensor:
    """Normalize `generate_greedy` output (`[B, <=max_new]` OR `[B, prompt+new]`) to new tokens `[B, K]`."""
    assert isinstance(out, torch.Tensor), f"Expected Tensor from generate_greedy, got {type(out)!r}"
    assert not out.is_floating_point(), f"Expected integer token IDs, got {out.dtype}"
    assert out.ndim == 2, f"Expected 2D [B, L] tensor from generate_greedy, got shape {tuple(out.shape)}"
    assert out.shape[0] == prompt_ids.shape[0], (
        f"Batch mismatch: expected {prompt_ids.shape[0]}, got {out.shape[0]}"
    )
    prompt_len = prompt_ids.shape[1]
    if out.shape[1] >= prompt_len and torch.equal(out[:, :prompt_len], prompt_ids):
        cont = out[:, prompt_len:]
        assert cont.shape[1] <= max_new_tokens, (
            f"Unexpected generate_greedy length {out.shape[1]} for prompt_len={prompt_len}, max_new_tokens={max_new_tokens}"
        )
        return cont
    if out.shape[1] <= max_new_tokens:
        return out
    raise AssertionError(
        f"Unexpected generate_greedy length {out.shape[1]} for prompt_len={prompt_len}, "
        f"max_new_tokens={max_new_tokens}: echoed prefix does not match prompt_ids"
    )


def make_tiny_config(**overrides: Any) -> Any:
    """Construct a tiny `WreathConfig` (`d_model=64, n_heads=4`) via public dataclass fields."""
    WreathConfig = import_contract("wreath_v12.wreath_layer", "WreathConfig")
    base_kwargs: dict[str, Any] = {
        "d_model": 64,
        "n_heads": 4,
        "n_wreath_heads": 1,
        "use_wreath": True,
        "wreath_mode": "reflection_crt",
        "clock_moduli": (4, 3),
        "alpha_deadzone": 0.05,
        "max_clk_angle": math.pi * 1.15,
        "use_conv_in_wreath": False,
        "snap_chunk_size": None,
        "precision": "fp32",
    }
    optional_defaults = {
        "vocab_size": 32,
        "n_layers": 4,
        "max_seq_len": 256,
        "dropout": 0.0,
    }
    if dataclasses.is_dataclass(WreathConfig):
        field_names = {f.name for f in dataclasses.fields(WreathConfig)}
    else:
        sig = inspect.signature(WreathConfig)
        field_names = set(sig.parameters)

    kwargs = {k: v for k, v in base_kwargs.items() if k in field_names}
    for k, v in optional_defaults.items():
        if k in field_names:
            kwargs[k] = v
    for k, v in overrides.items():
        if k in field_names:
            kwargs[k] = v
    return WreathConfig(**kwargs)


def make_tiny_model(**overrides: Any) -> tuple[Any, Any]:
    """Instantiate a tiny `Hybrid3to1WreathLM` (`d_model=64, n_heads=4`) and its config."""
    vocab_size = int(overrides.get("vocab_size", 32))
    cfg = make_tiny_config(**overrides)
    HybridLM = import_contract("wreath_v12.model", "Hybrid3to1WreathLM")
    sig = inspect.signature(HybridLM)
    if "vocab_size" in sig.parameters and not hasattr(cfg, "vocab_size"):
        model = HybridLM(cfg, vocab_size=vocab_size)
    else:
        model = HybridLM(cfg)
    return model, cfg


def generate_synthetic_samples(
    n_samples: int,
    n_ops: int | tuple[int, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Generate synthetic state-tracking samples via `wreath_v12.tasks` public API."""
    tasks_mod = importlib.import_module("wreath_v12.tasks")
    for fn_name in (
        "build_state_tracking_dataset",
        "generate_state_tracking_samples",
        "generate_samples",
        "make_state_tracking_dataset",
        "make_stateful_py_snippets",
        "sample_tasks",
    ):
        fn = getattr(tasks_mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            params = list(sig.parameters.keys())
            kwargs: dict[str, Any] = {}
            if "n_samples" in params:
                kwargs["n_samples"] = n_samples
            elif "num_samples" in params:
                kwargs["num_samples"] = n_samples
            elif "n" in params:
                kwargs["n"] = n_samples

            if "n_ops" in params:
                kwargs["n_ops"] = n_ops
            elif "ops" in params:
                kwargs["ops"] = n_ops
            elif "min_ops" in params and "max_ops" in params:
                lo, hi = n_ops if isinstance(n_ops, tuple) else (n_ops, n_ops)
                kwargs["min_ops"] = lo
                kwargs["max_ops"] = hi

            if "seed" in params:
                kwargs["seed"] = seed

            res = fn(**kwargs) if kwargs else fn(n_samples, n_ops, seed)
            # Normalize tuple(prompts, answers) if returned in legacy form.
            if (
                isinstance(res, tuple)
                and len(res) == 2
                and isinstance(res[0], list)
                and isinstance(res[1], list)
            ):
                return [
                    {"prompt": p, "answer": a, "target": a.strip()}
                    for p, a in zip(res[0], res[1])
                ]
            if isinstance(res, list):
                return res
            raise TypeError(f"{fn_name} returned unexpected type {type(res)!r}")
    raise AttributeError("wreath_v12.tasks exposes no public sample generator function")


def oracle_state_tracking_sample(n_ops: int, seed: int) -> tuple[str, str]:
    """Deterministic reference oracle matching `exp8`/`exp9d` syntax for verification."""
    rng = random.Random(seed)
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
    answer = f"{a},{b},{c},{clk}"
    return prompt, answer


def build_tiny_tokenizer(mode: str = "byte", vocab_size: int = 384) -> Any:
    """Create or train a tiny `UnifiedTokenizer` via public API."""
    UnifiedTokenizer = import_contract("wreath_v12.tokenizer", "UnifiedTokenizer")
    if mode == "byte":
        sig = inspect.signature(UnifiedTokenizer)
        if "mode" in sig.parameters:
            return UnifiedTokenizer(mode="byte")
        return UnifiedTokenizer()

    corpus = [
        "def add_mod(x, y):\n    return (x + y) % 12\n",
        "for i in range(10):\n    a, b = b, a\n",
        "import collections\nimport pathlib\n",
    ]
    for s in range(30):
        p, ans = oracle_state_tracking_sample(n_ops=(s % 5) + 1, seed=5000 + s)
        corpus.append(p + ans + "\n")

    for cls_fn_name in ("from_corpus", "train_from_texts", "train"):
        cls_fn = getattr(UnifiedTokenizer, cls_fn_name, None)
        if callable(cls_fn) and isinstance(
            inspect.getattr_static(UnifiedTokenizer, cls_fn_name),
            (classmethod, staticmethod),
        ):
            sig = inspect.signature(cls_fn)
            kwargs: dict[str, Any] = {}
            if "mode" in sig.parameters:
                kwargs["mode"] = mode
            if "vocab_size" in sig.parameters:
                kwargs["vocab_size"] = vocab_size
            return cls_fn(corpus, **kwargs)

    sig = inspect.signature(UnifiedTokenizer)
    init_kwargs: dict[str, Any] = {}
    if "mode" in sig.parameters:
        init_kwargs["mode"] = mode
    if "vocab_size" in sig.parameters:
        init_kwargs["vocab_size"] = vocab_size
    tok = UnifiedTokenizer(**init_kwargs)
    if hasattr(tok, "train") and callable(tok.train):
        train_sig = inspect.signature(tok.train)
        t_kwargs: dict[str, Any] = {}
        if "vocab_size" in train_sig.parameters:
            t_kwargs["vocab_size"] = vocab_size
        tok.train(corpus, **t_kwargs)
    return tok


def load_json_strict(path: Path) -> Any:
    """Load JSON strictly rejecting NaN/Infinity tokens."""
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Invalid JSON numeric constant {val!r} in {path}")

    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_const)


def find_result_jsons(prefix: str) -> list[Path]:
    """Deterministically discover result JSON artifacts matching `<prefix>*.json`."""
    if not RESULTS_DIR.exists():
        return []
    return sorted(RESULTS_DIR.glob(f"{prefix}*.json"))


def load_merged_result_json(prefix: str) -> dict[str, Any]:
    """Load and merge all `results/<prefix>*.json` artifacts cleanly."""
    files = find_result_jsons(prefix)
    assert files, f"No JSON artifacts found matching results/{prefix}*.json"
    variant_container_keys = ("runs", "variants", "models", "experiments", "results")
    merged: dict[str, Any] = {}
    seed_lists: list[list[Any]] = []
    n_eval_vals: list[int] = []

    for f in files:
        data = load_json_strict(f)
        assert isinstance(data, dict), f"Expected dict JSON in {f}"

        file_seeds = data.get("seeds")
        if isinstance(file_seeds, list):
            seed_lists.append(file_seeds)
        file_n_eval = data.get("eval_samples") or data.get("n_eval") or data.get("n_samples")
        if isinstance(file_n_eval, (int, float)) and not isinstance(file_n_eval, bool):
            n_eval_vals.append(int(file_n_eval))

        for k, v in data.items():
            if k in variant_container_keys and isinstance(v, dict):
                dst = merged.setdefault(k, {})
                for v_name, v_entry in v.items():
                    if isinstance(v_entry, dict):
                        entry_copy = dict(v_entry)
                        if isinstance(file_seeds, list) and "seeds" not in entry_copy:
                            entry_copy["seeds"] = list(file_seeds)
                        if file_n_eval is not None and not any(
                            nk in entry_copy for nk in ("eval_samples", "n_eval", "n_samples")
                        ):
                            entry_copy["eval_samples"] = int(file_n_eval)
                        if v_name in dst and isinstance(dst[v_name], dict):
                            dst[v_name] = {**dst[v_name], **entry_copy}
                        else:
                            dst[v_name] = entry_copy
                    else:
                        dst[v_name] = v_entry
            elif k == "val_modules" and isinstance(v, list):
                existing = merged.setdefault("val_modules", [])
                for item in v:
                    if item not in existing:
                        existing.append(item)
            elif k in ("zero_leakage_verified", "zero_leakage", "leakage_verified", "leakage_free") and isinstance(v, bool):
                merged[k] = (merged[k] and v) if k in merged and isinstance(merged[k], bool) else v
            elif k in ("tokenizer_roundtrip_pct", "roundtrip_pct") and isinstance(v, (int, float)):
                merged[k] = min(float(merged[k]), float(v)) if k in merged else float(v)
            elif k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = {**merged[k], **v}
            elif k not in merged:
                merged[k] = v

    if seed_lists:
        merged["seeds"] = min(seed_lists, key=lambda s: len(set(s)))
    if n_eval_vals:
        merged["eval_samples"] = min(n_eval_vals)
    return merged


def run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command in REPO_ROOT."""
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def dynamic_privacy_patterns() -> dict[str, re.Pattern[str]]:
    """Construct privacy regexes dynamically so tests/e2e/ contains zero banned literals."""
    user_dir = "/" + "Users" + "/"
    home_dir = "/" + "home" + "/"
    win_dir = "C:" + "\\" + "Users" + "\\"
    local_name = "mar" + "kus"
    country = "fin" + "land"
    city1 = "hel" + "sinki"
    city2 = "es" + "poo"
    city3 = "tam" + "pere"
    city4 = "tur" + "ku"
    city5 = "ou" + "lu"
    personal_domains = "|".join(
        [
            "gm" + "ail\\.com",
            "ya" + "hoo\\.com",
            "ic" + "loud\\.com",
            "hot" + "mail\\.com",
            "out" + "look\\.com",
            "pro" + "ton\\.me",
            "pro" + "tonmail\\.com",
        ]
    )
    return {
        "home_path": re.compile(
            re.escape(user_dir) + "|" + re.escape(home_dir) + "|" + re.escape(win_dir)
        ),
        "personal_email": re.compile(
            rf"[A-Za-z0-9._%+-]+@(?:{personal_domains})", re.IGNORECASE
        ),
        "phone": re.compile(
            r"(?<!\d)(?:\+(?:358|1|44|49|46|47)[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{2,4})(?!\d)"
        ),
        "ipv4": re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"
        ),
        "personal_id_or_loc": re.compile(
            rf"\b(?:{local_name}|{country}|{city1}|{city2}|{city3}|{city4}|{city5})\b",
            re.IGNORECASE,
        ),
    }


def iter_repo_text_files(include_allowlist: bool = True) -> list[Path]:
    """List repo text files excluding `.git`, caches, `.venv`, and binary weights."""
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "checkpoints", "models"}
    binary_exts = {".pt", ".safetensors", ".npz", ".gguf", ".png", ".jpg", ".pyc", ".pyo"}
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.suffix.lower() in binary_exts:
            continue
        if not include_allowlist and rel.as_posix() in PRIVACY_V110_ALLOWLIST:
            continue
        out.append(p)
    return out


def extract_metric_stat(container: Any, keys: tuple[str, ...]) -> float | None:
    """Extract a scalar float or `mean` field from nested result metric dicts."""
    if not isinstance(container, dict):
        return None
    for k in keys:
        if k in container:
            v = container[k]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                return float(v)
            if (
                isinstance(v, dict)
                and "mean" in v
                and isinstance(v["mean"], (int, float))
                and not isinstance(v["mean"], bool)
                and math.isfinite(v["mean"])
            ):
                return float(v["mean"])
        mean_k = f"{k}_mean"
        if (
            mean_k in container
            and isinstance(container[mean_k], (int, float))
            and not isinstance(container[mean_k], bool)
            and math.isfinite(container[mean_k])
        ):
            return float(container[mean_k])
    sub = container.get("final_greedy_generated")
    if isinstance(sub, dict):
        return extract_metric_stat(sub, keys)
    return None
