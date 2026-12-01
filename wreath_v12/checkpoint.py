"""Checkpoint saving, loading, JSON-primitive normalization, and privacy checks (wreath_v12)."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from wreath_v12.model import Hybrid3to1WreathLM
from wreath_v12.wreath_layer import WreathConfig

_CHECKPOINT_FORMAT_VERSION = "wreath_v12_ckpt_1"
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


def _to_json_primitives(obj: Any) -> Any:
    """Normalizes dataclasses, tuples, and Paths into strictly JSON-safe primitives."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_primitives(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _to_json_primitives(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_primitives(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _assert_privacy_clean(obj: Any) -> None:
    """Rejects local user paths or personal email addresses in serialized checkpoint metadata."""
    serialized = json.dumps(obj, sort_keys=True)
    if _USER_PATH_RE.search(serialized) is not None:
        raise ValueError("Privacy guard rejected local user path in checkpoint config/metadata.")
    for match in _EMAIL_RE.findall(serialized):
        if not match.endswith("@users.noreply.github.com"):
            raise ValueError("Privacy guard rejected personal email in checkpoint config/metadata.")


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: WreathConfig | dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Saves model weights, normalized config, and metadata + JSON sidecar."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_clean = _to_json_primitives(config)
    meta_clean = _to_json_primitives(metadata if metadata is not None else {})
    _assert_privacy_clean(cfg_clean)
    _assert_privacy_clean(meta_clean)

    state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    payload = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "state_dict": state_dict,
        "config": cfg_clean,
        "metadata": meta_clean,
    }
    torch.save(payload, out_path)

    sidecar = {
        "format_version": _CHECKPOINT_FORMAT_VERSION,
        "config": cfg_clean,
        "metadata": meta_clean,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "state_dict_keys": sorted(state_dict.keys()),
    }
    sidecar_path = out_path.with_suffix(".json")
    with open(sidecar_path, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2, sort_keys=True)

    return out_path


def load_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Loads `(state_dict, config_dict, metadata)` safely with `weights_only=True`."""
    ckpt_path = Path(path)
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    return payload["state_dict"], payload["config"], payload["metadata"]


def _config_from_dict(cfg_dict: dict[str, Any]) -> WreathConfig:
    cleaned = dict(cfg_dict)
    for tuple_key in ("clock_moduli", "wreath_layers", "snap_boundary_token_ids"):
        if tuple_key in cleaned and cleaned[tuple_key] is not None:
            cleaned[tuple_key] = tuple(int(x) for x in cleaned[tuple_key])
    for opt_tuple_key in ("layer_swap_heads", "layer_wreath_heads"):
        if opt_tuple_key in cleaned and cleaned[opt_tuple_key] is not None:
            cleaned[opt_tuple_key] = tuple(
                None if x is None else int(x) for x in cleaned[opt_tuple_key]
            )
    mode = cleaned.pop("wreath_mode", "reflection_crt")
    valid_fields = {f.name for f in dataclasses.fields(WreathConfig)}
    filtered = {k: v for k, v in cleaned.items() if k in valid_fields}
    return WreathConfig(wreath_mode=mode, **filtered)


def load_model_from_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> tuple[Hybrid3to1WreathLM, WreathConfig, dict[str, Any]]:
    """Loads a checkpoint and instantiates `Hybrid3to1WreathLM` with re-tied weights."""
    state_dict, cfg_dict, metadata = load_checkpoint(path, map_location=map_location)
    cfg = _config_from_dict(cfg_dict)
    model = Hybrid3to1WreathLM(cfg)
    model.load_state_dict(state_dict, strict=True)
    # Explicitly preserve weight tying after load_state_dict and device placement
    model.head.weight = model.emb.weight
    model.to(map_location)
    model.eval()
    return model, cfg, metadata
