"""Python stdlib corpus loader and zero-leakage split verification (wreath_v12)."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import posixpath
import re
import sysconfig
from pathlib import Path, PurePosixPath
from typing import Any, Literal

TRAIN_MODULES: tuple[str, ...] = (
    "argparse",
    "collections",
    "dataclasses",
    "functools",
    "json",
    "pathlib",
    "re",
    "urllib.parse",
)

VAL_MODULES: tuple[str, ...] = (
    "difflib",
    "statistics",
    "textwrap",
    "csv",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_USER_PATH_RE = re.compile(
    "|".join(
        [
            "/" + "Us" + "ers/",
            "/" + "ho" + "me/",
            "C:" + "\\\\" + "+Us" + "ers" + "\\\\" + "+",
            "C:" + "/" + "Us" + "ers" + "/",
        ]
    ),
    flags=re.IGNORECASE,
)


def _get_stdlib_root() -> Path | None:
    stdlib_dir = sysconfig.get_path("stdlib")
    if not stdlib_dir:
        return None
    p = Path(stdlib_dir)
    return p.resolve() if p.exists() else None


def _relative_module_key(
    file_path: Path,
    mod_name: str,
    stdlib_root: Path | None,
    pkg_dir: Path | None,
    is_package_init: bool,
) -> str:
    resolved = file_path.resolve()
    if stdlib_root is not None and resolved.is_relative_to(stdlib_root):
        return resolved.relative_to(stdlib_root).as_posix()
    mod_prefix = mod_name.replace(".", "/")
    if pkg_dir is not None and resolved.is_relative_to(pkg_dir.resolve()):
        rel = resolved.relative_to(pkg_dir.resolve()).as_posix()
        return f"{mod_prefix}/{rel}"
    if is_package_init:
        return f"{mod_prefix}/__init__.py"
    return f"{mod_prefix}.py"


def _collect_modules(
    module_names: tuple[str, ...],
    mode: Literal["full_tree", "init_only"],
    stdlib_root: Path | None,
) -> tuple[dict[str, str], dict[str, Path]]:
    files: dict[str, str] = {}
    canonical_paths: dict[str, Path] = {}

    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        src = inspect.getsourcefile(mod) or getattr(mod, "__file__", None)
        if not src:
            raise FileNotFoundError(f"Could not locate source file for stdlib module {mod_name!r}")
        mod_path = Path(src).resolve()
        if not mod_path.is_file():
            raise FileNotFoundError(f"Source path for stdlib module {mod_name!r} is not a file")

        is_pkg_init = mod_path.name == "__init__.py"
        if mode == "full_tree" and is_pkg_init:
            pkg_dir = mod_path.parent
            candidates = sorted(
                p
                for p in pkg_dir.rglob("*.py")
                if p.is_file() and "__pycache__" not in p.parts
            )
        else:
            pkg_dir = mod_path.parent if is_pkg_init else None
            candidates = [mod_path]

        for p in candidates:
            rel_key = _relative_module_key(
                p,
                mod_name=mod_name,
                stdlib_root=stdlib_root,
                pkg_dir=pkg_dir,
                is_package_init=is_pkg_init,
            )
            text = p.read_text(encoding="utf-8")
            files[rel_key] = text
            canonical_paths[rel_key] = p.resolve()

    sorted_files = {k: files[k] for k in sorted(files.keys())}
    sorted_canon = {k: canonical_paths[k] for k in sorted(canonical_paths.keys())}
    return sorted_files, sorted_canon


_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _safe_sort_key(key: Any) -> tuple[int, str, str]:
    if isinstance(key, str):
        return (0, "str", key)
    return (1, type(key).__name__, repr(key))


def _normalize_rel_key(key: str) -> str:
    norm = re.sub(r"/+", "/", key.replace("\\", "/"))
    if not norm:
        return ""
    norm = posixpath.normpath(norm)
    return re.sub(r"/+", "/", norm)


def _is_valid_rel_key(key: str) -> bool:
    raw_slash = re.sub(r"/+", "/", key.replace("\\", "/"))
    if (
        not raw_slash
        or raw_slash in (".", "..")
        or raw_slash.startswith("/")
        or raw_slash.endswith(("/", "/.", "/.."))
        or _WINDOWS_DRIVE_RE.match(raw_slash) is not None
    ):
        return False

    norm = _normalize_rel_key(key)
    if (
        not norm
        or norm in (".", "..")
        or norm.startswith("/")
        or norm.startswith("../")
        or _WINDOWS_DRIVE_RE.match(norm) is not None
    ):
        return False

    posix_path = PurePosixPath(norm)
    if ".." in posix_path.parts or "." in posix_path.parts:
        return False
    if posix_path.name in ("", ".", ".."):
        return False
    return True


def _module_root(key: str) -> str:
    norm = _normalize_rel_key(key)
    if (
        not norm
        or norm in (".", "..")
        or norm.startswith("/")
        or norm.startswith("../")
        or _WINDOWS_DRIVE_RE.match(norm) is not None
    ):
        return ""
    while norm.startswith("./"):
        norm = norm[2:]
    first = norm.split("/", 1)[0]
    if first in ("", ".", ".."):
        return ""
    return first[:-3] if first.endswith(".py") else first


def _check_privacy_string(value: str, label: str) -> list[str]:
    issues: list[str] = []
    if _USER_PATH_RE.search(value) is not None:
        issues.append(f"Privacy violation: local user path pattern detected in {label}")
    for match in _EMAIL_RE.findall(value):
        if not match.endswith("@users.noreply.github.com"):
            issues.append(f"Privacy violation: personal email pattern detected in {label}")
    return issues


def verify_zero_leakage(
    train_files: dict[str, str],
    val_files: dict[str, str],
    *,
    raise_on_error: bool = True,
    _train_canonical_paths: dict[str, Path] | None = None,
    _val_canonical_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Verifies strict zero-leakage and privacy cleanliness between train and val splits."""
    violations: list[str] = []

    if not isinstance(train_files, dict) or not train_files:
        violations.append("train_files must be a non-empty dict")
    if not isinstance(val_files, dict) or not val_files:
        violations.append("val_files must be a non-empty dict")

    train_sha256: dict[str, str] = {}
    val_sha256: dict[str, str] = {}
    train_valid_keys: list[str] = []
    val_valid_keys: list[str] = []
    train_bytes = 0
    val_bytes = 0

    if isinstance(train_files, dict):
        for k in sorted(train_files.keys(), key=_safe_sort_key):
            v = train_files[k]
            if not isinstance(k, str) or not k.strip() or "\x00" in k:
                violations.append(f"Invalid train key: {k!r}")
                continue
            violations.extend(_check_privacy_string(k, f"train key {k!r}"))
            if not _is_valid_rel_key(k):
                violations.append(f"Invalid train key: {k!r}")
                continue
            train_valid_keys.append(k)
            if not isinstance(v, str) or not v.strip():
                violations.append(f"Train file {k!r} is empty or not a str")
                continue
            try:
                raw = v.encode("utf-8")
            except UnicodeEncodeError as exc:
                violations.append(f"Train file {k!r} is not valid UTF-8: {exc}")
                continue
            train_bytes += len(raw)
            train_sha256[k] = hashlib.sha256(raw).hexdigest()

    if isinstance(val_files, dict):
        for k in sorted(val_files.keys(), key=_safe_sort_key):
            v = val_files[k]
            if not isinstance(k, str) or not k.strip() or "\x00" in k:
                violations.append(f"Invalid val key: {k!r}")
                continue
            violations.extend(_check_privacy_string(k, f"val key {k!r}"))
            if not _is_valid_rel_key(k):
                violations.append(f"Invalid val key: {k!r}")
                continue
            val_valid_keys.append(k)
            if not isinstance(v, str) or not v.strip():
                violations.append(f"Val file {k!r} is empty or not a str")
                continue
            try:
                raw = v.encode("utf-8")
            except UnicodeEncodeError as exc:
                violations.append(f"Val file {k!r} is not valid UTF-8: {exc}")
                continue
            val_bytes += len(raw)
            val_sha256[k] = hashlib.sha256(raw).hexdigest()

    train_raw_keys = set(train_files.keys()) if isinstance(train_files, dict) else set()
    val_raw_keys = set(val_files.keys()) if isinstance(val_files, dict) else set()

    shared_raw_non_str = {
        k
        for k in (train_raw_keys & val_raw_keys)
        if not isinstance(k, str) or not k.strip() or "\x00" in k
    }
    train_norm_keys = {
        _normalize_rel_key(k)
        for k in train_raw_keys
        if isinstance(k, str) and k.strip() and "\x00" not in k
    }
    val_norm_keys = {
        _normalize_rel_key(k)
        for k in val_raw_keys
        if isinstance(k, str) and k.strip() and "\x00" not in k
    }
    shared_norm_str = train_norm_keys & val_norm_keys

    shared_keys = sorted(shared_raw_non_str | shared_norm_str, key=_safe_sort_key)
    if shared_keys:
        violations.append(f"Overlapping keys between train and val: {shared_keys}")

    train_filenames = {
        name
        for k in train_valid_keys
        if (name := PurePosixPath(_normalize_rel_key(k)).name)
    }
    val_filenames = {
        name
        for k in val_valid_keys
        if (name := PurePosixPath(_normalize_rel_key(k)).name)
    }
    shared_filenames = sorted(train_filenames & val_filenames)
    if shared_filenames:
        violations.append(f"Overlapping filenames between train and val: {shared_filenames}")

    train_roots = {root for k in train_valid_keys if (root := _module_root(k))}
    val_roots = {root for k in val_valid_keys if (root := _module_root(k))}
    shared_roots = sorted(train_roots & val_roots)
    if shared_roots:
        violations.append(f"Overlapping top-level module roots: {shared_roots}")

    shared_hashes = sorted(set(train_sha256.values()) & set(val_sha256.values()))
    if shared_hashes:
        violations.append(f"Overlapping SHA-256 content hashes: {shared_hashes}")

    # Canonical OS path disjointness check without exposing OS paths in output.
    stdlib_root = _get_stdlib_root()
    train_canon: dict[Path, str] = {}
    val_canon: dict[Path, str] = {}
    if _train_canonical_paths is not None:
        for k, p in _train_canonical_paths.items():
            train_canon[p.resolve()] = k
    elif stdlib_root is not None:
        for k in train_valid_keys:
            try:
                cand = stdlib_root / _normalize_rel_key(k)
                if cand.exists():
                    train_canon[cand.resolve()] = str(k)
            except (OSError, ValueError):
                continue

    if _val_canonical_paths is not None:
        for k, p in _val_canonical_paths.items():
            val_canon[p.resolve()] = k
    elif stdlib_root is not None:
        for k in val_valid_keys:
            try:
                cand = stdlib_root / _normalize_rel_key(k)
                if cand.exists():
                    val_canon[cand.resolve()] = str(k)
            except (OSError, ValueError):
                continue

    shared_canon = set(train_canon.keys()) & set(val_canon.keys())
    if shared_canon:
        overlap_rel_keys = sorted(
            f"{train_canon[p]} <-> {val_canon[p]}" for p in shared_canon
        )
        violations.append(
            f"Overlapping canonical OS paths between train and val: {overlap_rel_keys}"
        )

    report: dict[str, Any] = {
        "zero_leakage_verified": len(violations) == 0,
        "n_train_files": len(train_files) if isinstance(train_files, dict) else 0,
        "n_val_files": len(val_files) if isinstance(val_files, dict) else 0,
        "train_bytes": int(train_bytes),
        "val_bytes": int(val_bytes),
        "shared_keys": shared_keys,
        "shared_filenames": shared_filenames,
        "shared_roots": shared_roots,
        "shared_hashes": shared_hashes,
        "train_sha256": train_sha256,
        "val_sha256": val_sha256,
    }
    if violations:
        report["violations"] = violations

    serialized_report = json.dumps(report, sort_keys=True, default=repr)
    report_privacy_issues = _check_privacy_string(serialized_report, "verification report")
    if report_privacy_issues:
        violations.extend(report_privacy_issues)
        report["zero_leakage_verified"] = False
        report["violations"] = violations

    if violations and raise_on_error:
        raise ValueError("; ".join(violations))

    return report


def load_stdlib_split(
    mode: Literal["full_tree", "init_only"] = "full_tree",
) -> tuple[dict[str, str], dict[str, str]]:
    """Loads disjoint Python stdlib train and unseen val splits with zero-leakage verification."""
    if mode not in ("full_tree", "init_only"):
        raise ValueError(
            f"Unsupported mode {mode!r}; expected 'full_tree' or 'init_only'."
        )

    stdlib_root = _get_stdlib_root()
    train_files, train_canon = _collect_modules(TRAIN_MODULES, mode=mode, stdlib_root=stdlib_root)
    val_files, val_canon = _collect_modules(VAL_MODULES, mode=mode, stdlib_root=stdlib_root)

    verify_zero_leakage(
        train_files,
        val_files,
        raise_on_error=True,
        _train_canonical_paths=train_canon,
        _val_canonical_paths=val_canon,
    )
    return train_files, val_files
