"""M3 Suite 4: Automated privacy audit, local-only git checks, and structured JSON artifact validation."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest

from wreath_v12.eval_utils import aggregate_seed_metrics


_REPO_ROOT = Path(__file__).resolve().parents[1]
_RESULTS_DIR = _REPO_ROOT / "results"
_EXPECTED_GIT_USER = "Manageriii"
_EXPECTED_GIT_EMAIL = "333952706+Manageriii@users.noreply.github.com"
_EXPECTED_REMOTE = "https://github.com/Manageriii/wreath-deltanet.git"

_V110_ALLOWLIST = frozenset(
    {
        "LICENSE",
        "README.md",
        ".zenodo.json",
        "PAPER_DRAFT.md",
        ".github/FUNDING.yml",
        "exp9_intermediate_state_feedback.py",
        "exp9d_varlen_nope_wreath.py",
    }
)


def _dynamic_privacy_patterns() -> dict[str, re.Pattern[str]]:
    u_dir = "/" + "Us" + "ers/"
    h_dir = "/" + "ho" + "me/"
    w_dir = "C:" + "\\" + "Us" + "ers" + "\\"
    local_id = "mar" + "kus"
    country = "fin" + "land"
    cities = ("hel" + "sinki", "es" + "poo", "tam" + "pere", "tur" + "ku", "ou" + "lu")
    domains = "|".join(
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
        "home_path": re.compile(re.escape(u_dir) + "|" + re.escape(h_dir) + "|" + re.escape(w_dir)),
        "personal_email": re.compile(rf"[A-Za-z0-9._%+-]+@(?:{domains})", re.IGNORECASE),
        "all_email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        "phone": re.compile(
            r"(?<!\d)(?:\+(?:358|1|44|49|46|47)[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{2,4})(?!\d)"
        ),
        "ipv4": re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"
        ),
        "personal_id_or_loc": re.compile(
            rf"\b(?:{local_id}|{country}|{'|'.join(cities)})\b",
            re.IGNORECASE,
        ),
    }


def _iter_repo_text_files(*, include_allowlist: bool) -> list[Path]:
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".venv", "checkpoints", "models"}
    binary_exts = {".pt", ".safetensors", ".npz", ".gguf", ".png", ".jpg", ".pyc", ".pyo"}
    out: list[Path] = []
    for p in sorted(_REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(_REPO_ROOT)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if p.suffix.lower() in binary_exts:
            continue
        if not include_allowlist and rel.as_posix() in _V110_ALLOWLIST:
            continue
        out.append(p)
    return out


def _load_json_strict(path: Path) -> Any:
    def _reject_const(val: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {val!r} in {path}")

    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh, parse_constant=_reject_const)


def _run_git(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=_REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def _assert_all_numeric_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_numeric_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_numeric_finite(v, f"{path}[{idx}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        assert math.isfinite(float(obj)), f"Non-finite number at {path}: {obj!r}"


def _assert_nested_stats_match(recomputed: Any, stored: Any, path: str = "") -> None:
    if isinstance(recomputed, dict):
        assert isinstance(stored, dict), f"Expected dict at {path}"
        for k, rv in recomputed.items():
            assert k in stored, f"Missing key {k!r} at {path}"
            _assert_nested_stats_match(rv, stored[k], f"{path}.{k}")
    elif isinstance(recomputed, (int, float)) and not isinstance(recomputed, bool):
        assert isinstance(stored, (int, float)) and not isinstance(stored, bool), f"Type mismatch at {path}"
        assert float(stored) == pytest.approx(float(recomputed), abs=1e-6), (
            f"Aggregation mismatch at {path}: stored={stored} vs recomputed={recomputed}"
        )


def test_repository_privacy_and_no_push_scripts() -> None:
    pats = _dynamic_privacy_patterns()

    # Check home paths, personal emails, and phones across all text files (including allowlist)
    for p in _iter_repo_text_files(include_allowlist=True):
        rel = p.relative_to(_REPO_ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert pats["home_path"].search(txt) is None, f"Home path in {rel}"
        assert pats["personal_email"].search(txt) is None, f"Personal email in {rel}"
        assert pats["phone"].search(txt) is None, f"Phone pattern in {rel}"

        # In v1.2 files, any email must be the noreply GitHub address
        if rel not in _V110_ALLOWLIST:
            for em in pats["all_email"].findall(txt):
                assert em == _EXPECTED_GIT_EMAIL, f"Unexpected email {em!r} in {rel}"

    # Check personal names/locations and IPv4 literals in all v1.2 files (excluding v1.1.0 allowlist)
    for p in _iter_repo_text_files(include_allowlist=False):
        rel = p.relative_to(_REPO_ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if rel == "LAB_NOTEBOOK.md":
            idx = txt.find("v1.2")
            scan_txt = txt[idx:] if idx != -1 else ""
        else:
            scan_txt = txt
        assert pats["personal_id_or_loc"].search(scan_txt) is None, (
            f"Personal identifier/location in {rel}"
        )
        assert pats["ipv4"].search(scan_txt) is None, f"IPv4 literal in {rel}"

    # Non-test Python/shell scripts must not contain push/upload commands
    push_cmd = "git " + "push"
    zenodo_api = "zeno" + "do.org/api"
    for p in _iter_repo_text_files(include_allowlist=True):
        if p.suffix not in {".py", ".sh"}:
            continue
        rel = p.relative_to(_REPO_ROOT).as_posix()
        if rel.startswith("tests/"):
            continue
        lower_txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        assert push_cmd not in lower_txt, f"Disallowed push literal in {rel}"
        assert zenodo_api not in lower_txt, f"Disallowed upload API literal in {rel}"


def test_gitignore_and_local_only_git_state() -> None:
    gi = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("checkpoints/", "models/", "*.safetensors", "*.pt", "*.npz", "*.gguf"):
        assert pattern in gi, f"Missing {pattern!r} in .gitignore"

    name = _run_git(["config", "--local", "user.name"])
    email = _run_git(["config", "--local", "user.email"])
    remotes = _run_git(["remote", "-v"])
    ls_files = _run_git(["ls-files"])
    tags = _run_git(["tag", "-l"])

    assert name.returncode == 0 and name.stdout.strip() == _EXPECTED_GIT_USER
    assert email.returncode == 0 and email.stdout.strip() == _EXPECTED_GIT_EMAIL
    assert remotes.returncode == 0 and _EXPECTED_REMOTE in remotes.stdout
    remote_names = {ln.split()[0] for ln in remotes.stdout.strip().splitlines() if ln.strip()}
    assert remote_names == {"origin"}

    tracked = [ln.strip() for ln in ls_files.stdout.splitlines() if ln.strip()]
    assert not any(
        f.startswith("checkpoints/") or f.endswith((".pt", ".safetensors", ".npz", ".gguf"))
        for f in tracked
    )

    tag_list = [ln.strip() for ln in tags.stdout.splitlines() if ln.strip()]
    allowed_tag_re = re.compile(r"^v\d+\.\d+\.\d+$")
    assert all(allowed_tag_re.match(t) for t in tag_list), f"Unexpected git tags: {tag_list}"


def test_experiment_jsons_strict_aggregation_and_honest_reporting() -> None:
    exp10_path = _RESULTS_DIR / "exp10_decay_root_cause_ablations.json"
    exp11_path = _RESULTS_DIR / "exp11_long_horizon_breakthroughs.json"
    exp12_path = _RESULTS_DIR / "exp12_unified_bpe_stdlib.json"

    exp10 = _load_json_strict(exp10_path)
    exp11 = _load_json_strict(exp11_path)
    exp12 = _load_json_strict(exp12_path)

    for obj in (exp10, exp11, exp12):
        _assert_all_numeric_finite(obj)
        assert obj["zero_leakage_verified"] is True
        assert int(obj["eval_samples"]) >= 80
        assert obj["eval_mode"] == "greedy"

    assert len(set(exp10["seeds"])) >= 3
    assert len(set(exp11["seeds"])) == 5
    assert len(set(exp12["seeds"])) == 5
    assert exp12["tokenizer_roundtrip_pct"] == pytest.approx(100.0)
    assert exp12["val_bytes"] == 187376
    assert exp12["train_bytes"] == 568082

    # Recompute mean/std/min/max/n from per_seed across EVERY run in exp10, exp11, exp12
    for label, data, min_seeds in (
        ("exp10", exp10, 3),
        ("exp11", exp11, 5),
        ("exp12", exp12, 5),
    ):
        for rname, rentry in data["runs"].items():
            ps = rentry["per_seed"]
            ps_list = list(ps.values()) if isinstance(ps, dict) else ps
            assert len(ps_list) >= min_seeds, f"{label}:{rname} has only {len(ps_list)} seeds"
            recomputed = aggregate_seed_metrics([s["evaluations"] for s in ps_list])
            _assert_nested_stats_match(recomputed, rentry["evaluations"], f"{label}.{rname}.evaluations")

    # Verify transparent reporting of negative & mixed findings (non-cherry-picked)
    # 1. exp10 negative baselines & LOO ablations
    for neg_key in (
        "A1_deltanet_inter",
        "A2_exp9d_baseline",
        "C1_loo_hb_capped_1refl",
        "C2_loo_clk_capped_64deg",
        "C3_loo_no_alpha_deadzone",
        "C4_loo_conv_smear_tok_snap",
    ):
        assert neg_key in exp10["runs"]
    assert exp10["runs"]["A2_exp9d_baseline"]["evaluations"]["tracker_enabled_snapped_C8"]["unseen_32op"]["whole_exact"]["mean"] < 20.0

    # 2. exp11 baselines & fp32 seed=42 128-op mixed drop
    assert "exp9d_baseline_fp32" in exp11["runs"]
    assert "deltanet_baseline_fp32" in exp11["runs"]
    assert exp11["runs"]["exp9d_baseline_fp32"]["evaluations"]["tracker_enabled_snapped"]["unseen_32op"]["whole_exact"]["mean"] < 20.0
    fp32_seed42_128 = exp11["runs"]["reflection_crt_fp32"]["per_seed"]["42"]["evaluations"]["tracker_enabled_snapped"]["unseen_128op"]["whole_exact"]
    assert fp32_seed42_128 < 50.0

    # 3. exp12 negative byte/bpe tracking runs & seed=2026 64-op dip
    byte_run = exp12["runs"]["unified_wreath_mixed_byte"]
    bpe_run = exp12["runs"]["unified_wreath_mixed_bpe"]
    assert byte_run["stdlib_ppl"]["byte_normalized_ppl"]["mean"] > 10.50
    assert byte_run["evaluations"]["tracker_enabled_snapped"]["unseen_6op"]["whole_exact"]["mean"] < 20.0
    assert bpe_run["evaluations"]["tracker_enabled_snapped"]["unseen_6op"]["whole_exact"]["mean"] < 20.0
    seed2026_64 = exp12["runs"]["unified_wreath_mixed_superbpe_op_atomic"]["per_seed"]["2026"]["evaluations"]["tracker_enabled_snapped"]["unseen_64op"]["whole_exact"]
    assert seed2026_64 < 40.0


def test_verification_summary_json_strict_schema() -> None:
    summary_path = _RESULTS_DIR / "verification_summary.json"
    assert summary_path.is_file(), "Missing results/verification_summary.json"
    summary = _load_json_strict(summary_path)
    _assert_all_numeric_finite(summary)

    assert summary["all_passed"] is True
    assert summary["overall_status"] == "passed"
    assert summary["status"] == "passed"

    checks = summary["checks"]
    assert isinstance(checks, dict)
    for kw in ("smoke", "gradient", "greedy", "ablation", "leakage", "privacy"):
        matched = [v for k, v in checks.items() if kw in k.lower()]
        assert matched, f"Missing check keyword {kw!r} in verification_summary.json"
        for entry in matched:
            assert entry["status"] == "passed"
            assert entry["passed"] is True
            assert entry["failed"] == 0

    repro = summary["reproduction_commands"]
    repro_str = "\n".join(repro)
    for script in (
        "exp10_decay_root_cause_ablations.py",
        "exp11_long_horizon_breakthroughs.py",
        "exp12_unified_bpe_stdlib.py",
        "pytest tests/ --ignore=tests/e2e",
        "pytest tests/e2e",
    ):
        assert script in repro_str
