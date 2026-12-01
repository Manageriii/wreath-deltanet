"""M3 Suite 3: Checkpoint inventory, save/load parity, live same-checkpoint ablations, and stdlib PPL."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from wreath_v12 import (
    DEFAULT_EVAL_SEEDS,
    VALID_MODES,
    Hybrid3to1WreathLM,
    OpLevelTokenizer,
    UnifiedTokenizer,
    WreathConfig,
    build_state_tracking_dataset,
    eval_state_tracking_greedy,
    eval_text_ppl,
    load_checkpoint,
    load_model_from_checkpoint,
    load_stdlib_split,
    save_checkpoint,
)


_CKPT_DIR = Path("checkpoints")
_TOK_DIR = _CKPT_DIR / "exp12_tokenizers"


def _snapshot_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _assert_state_unchanged(model: torch.nn.Module, before: dict[str, torch.Tensor]) -> None:
    after = model.state_dict()
    assert set(after.keys()) == set(before.keys())
    for k in before:
        assert torch.equal(after[k], before[k]), f"Parameter/buffer mutated: {k}"


def test_saved_checkpoint_and_tokenizer_inventory() -> None:
    assert _CKPT_DIR.is_dir()
    exp11_pts = sorted(_CKPT_DIR.glob("exp11_*.pt"))
    exp11_jsons = sorted(_CKPT_DIR.glob("exp11_*.json"))
    exp12_pts = sorted(_CKPT_DIR.glob("exp12_*.pt"))
    exp12_jsons = sorted(_CKPT_DIR.glob("exp12_*.json"))

    assert len(exp11_pts) == 25
    assert len(exp11_jsons) == 25
    assert len(exp12_pts) == 45
    assert len(exp12_jsons) == 45
    assert {p.stem for p in exp11_pts} == {p.stem for p in exp11_jsons}
    assert {p.stem for p in exp12_pts} == {p.stem for p in exp12_jsons}

    for mode in VALID_MODES:
        tdir = _TOK_DIR / mode
        assert tdir.is_dir(), f"Missing saved tokenizer directory: {tdir}"
        assert (tdir / "tokenizer.json").is_file()
        assert (tdir / "tokenizer_config.json").is_file()

    # Spot-check sidecar schemas
    for sidecar_path in (exp11_jsons[0], exp12_jsons[0]):
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert sidecar["format_version"] == "wreath_v12_ckpt_1"
        assert isinstance(sidecar["config"], dict)
        assert isinstance(sidecar["metadata"], dict)
        assert int(sidecar["param_count"]) > 0
        assert isinstance(sidecar["state_dict_keys"], list) and len(sidecar["state_dict_keys"]) > 0


def test_checkpoint_save_load_roundtrip_and_privacy_guard(tmp_path: Path) -> None:
    torch.manual_seed(55)
    cfg = WreathConfig.reflection_crt(
        d_model=48,
        n_heads=4,
        n_wreath_heads=2,
        vocab_size=32,
        use_chunk_parallel_scan=False,
    )
    model = Hybrid3to1WreathLM(cfg)
    model.eval()

    ckpt_path = tmp_path / "tiny_ckpt.pt"
    out_path = save_checkpoint(
        ckpt_path,
        model,
        cfg,
        metadata={"variant": "tiny_unit_test", "seed": 55},
    )
    assert out_path.is_file()
    assert out_path.with_suffix(".json").is_file()

    sd_raw, cfg_raw, meta_raw = load_checkpoint(out_path, map_location="cpu")
    assert cfg_raw["d_model"] == 48
    assert meta_raw["variant"] == "tiny_unit_test"

    reloaded, reloaded_cfg, reloaded_meta = load_model_from_checkpoint(out_path, map_location="cpu")
    assert reloaded_cfg.d_model == 48
    assert reloaded_meta["seed"] == 55
    assert reloaded.head.weight is reloaded.emb.weight

    orig_sd = model.state_dict()
    load_sd = reloaded.state_dict()
    assert set(orig_sd.keys()) == set(load_sd.keys())
    max_diff = max(float((orig_sd[k] - load_sd[k]).abs().max().item()) for k in orig_sd)
    assert max_diff == 0.0
    assert set(sd_raw.keys()) == set(orig_sd.keys())

    x = torch.randint(1, 32, (2, 10), dtype=torch.long)
    orig_logits = model.forward(x, tracker_enabled=True)["logits"]
    load_logits = reloaded.forward(x, tracker_enabled=True)["logits"]
    assert torch.equal(orig_logits, load_logits)

    orig_gen = model.generate_greedy(x, max_new_tokens=5, tracker_enabled=True)
    load_gen = reloaded.generate_greedy(x, max_new_tokens=5, tracker_enabled=True)
    assert torch.equal(orig_gen, load_gen)

    # Privacy guard rejects local user paths and personal email domains
    bad_path_str = ("/" + "Us" + "ers/") + "alice/model.pt"
    bad_email_str = "alice" + "@" + "gm" + "ail.com"
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path / "bad_path.pt", model, cfg, metadata={"local": bad_path_str})
    with pytest.raises(ValueError):
        save_checkpoint(tmp_path / "bad_email.pt", model, cfg, metadata={"author": bad_email_str})


@pytest.mark.parametrize(
    "ckpt_name",
    (
        "exp11_reflection_crt_fp32_seed42.pt",
        "exp11_reflection_crt_bf16_seed42.pt",
        "exp11_reflection_crt_fp8_sim_seed42.pt",
    ),
)
def test_live_exp11_same_checkpoint_ablations(ckpt_name: str) -> None:
    ckpt_path = _CKPT_DIR / ckpt_name
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    model, cfg, _ = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    assert model.head.weight is model.emb.weight
    before = _snapshot_state(model)

    tok = OpLevelTokenizer()
    snap_sz = cfg.snap_chunk_size or 8
    device = torch.device("cpu")

    for n_ops in (14, 32):
        samples = build_state_tracking_dataset(
            20, n_ops=n_ops, seed=DEFAULT_EVAL_SEEDS[n_ops], tokenizer=tok
        )
        res_snapped = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=True, snap_chunk=snap_sz
        )
        res_unsnapped = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=True, snap_chunk=None
        )
        res_disabled = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=False, snap_chunk=None
        )

        for res in (res_snapped, res_unsnapped, res_disabled):
            assert math.isfinite(res["whole_exact"])
            assert 0.0 <= res["whole_exact"] <= 100.0

        assert res_snapped["whole_exact"] - res_disabled["whole_exact"] >= 50.0, (
            f"{ckpt_name} {n_ops}-op snapped={res_snapped['whole_exact']} vs disabled={res_disabled['whole_exact']}"
        )
        assert res_unsnapped["whole_exact"] - res_disabled["whole_exact"] >= 50.0, (
            f"{ckpt_name} {n_ops}-op unsnapped={res_unsnapped['whole_exact']} vs disabled={res_disabled['whole_exact']}"
        )

    _assert_state_unchanged(model, before)


def test_live_exp12_flagship_same_checkpoint_ablations_and_full_val_ppl() -> None:
    ckpt_path = _CKPT_DIR / "exp12_unified_wreath_mixed_superbpe_op_atomic_seed42.pt"
    assert ckpt_path.is_file(), f"Missing flagship checkpoint: {ckpt_path}"

    model, cfg, _ = load_model_from_checkpoint(ckpt_path, map_location="cpu")
    assert model.head.weight is model.emb.weight
    before = _snapshot_state(model)

    tok = UnifiedTokenizer.load(_TOK_DIR / "superbpe_op_atomic")
    snap_sz = cfg.snap_chunk_size or 8
    device = torch.device("cpu")

    for n_ops in (14, 32):
        samples = build_state_tracking_dataset(
            20, n_ops=n_ops, seed=DEFAULT_EVAL_SEEDS[n_ops], tokenizer=tok
        )
        res_snapped = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=True, snap_chunk=snap_sz
        )
        res_unsnapped = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=True, snap_chunk=None
        )
        res_disabled = eval_state_tracking_greedy(
            model, samples, tok, device, tracker_enabled=False, snap_chunk=None
        )

        assert res_snapped["whole_exact"] - res_disabled["whole_exact"] >= 50.0
        assert res_unsnapped["whole_exact"] - res_disabled["whole_exact"] >= 50.0

    # Live full VAL_MODULES evaluation verifying exact 187,376 bytes and PPL targets
    _, val_files = load_stdlib_split("full_tree")
    ppl_res = eval_text_ppl(
        model,
        val_files,
        tok,
        device,
        seq_len=160,
        tracker_enabled=True,
        snap_chunk=snap_sz,
        batch_size=32,
    )
    assert ppl_res["total_bytes"] == 187376
    assert ppl_res["byte_normalized_ppl"] <= 10.50
    assert ppl_res["bpb"] <= 3.39
    assert ppl_res["byte_normalized_ppl"] == pytest.approx(2.0 ** ppl_res["bpb"], rel=1e-6)
    assert ppl_res["bytes_per_token"] >= 2.5

    _assert_state_unchanged(model, before)
