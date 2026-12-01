# Checkpoints, Safety Tests & Scientific Honesty

Good research isn't just about getting a high score—it's about **proving you didn't fool yourself**. `wreath-deltanet` v1.2 enforces five automated safety gates (`33/33` unit/safety/adversarial `pytest` checks + `138/138` end-to-end tests = **`171/171` total passing**, plus `results/verification_summary.json`).

---

## 1. Checkpointing: `.pt` Weights + `.json` Sidecars + Weight Tying

In [../wreath_v12/checkpoint.py](../wreath_v12/checkpoint.py), every trained model is saved under the gitignored `checkpoints/` directory (`140` checkpoint/sidecar files: `25` `.pt` + `25` `.json` for `exp11`, `45` `.pt` + `45` `.json` for `exp12`, plus `4` tokenizer folders under `checkpoints/exp12_tokenizers/`):

1. **`save_checkpoint(path, model, config, metadata)`:**
   - Normalizes dataclasses (`WreathConfig`) and paths to JSON primitives, runs `_assert_privacy_clean(...)` to reject any local user path or personal email, and saves `state_dict` + `config` + `metadata` to `.pt`, plus a human-readable `.json` sidecar with `param_count` and sorted `state_dict_keys`.
2. **`load_checkpoint(path)` & `load_model_from_checkpoint(path)`:**
   - Uses `torch.load(..., weights_only=True)` so loading cannot run arbitrary pickle code!
   - Reconstructs `Hybrid3to1WreathLM(cfg)`, loads weights with `strict=True`, and **explicitly re-ties `model.head.weight = model.emb.weight`** (and puts the model in `.eval()` mode).

```python
from wreath_v12.checkpoint import load_model_from_checkpoint

# Load a saved exp11 checkpoint safely on CPU
model, cfg, meta = load_model_from_checkpoint(
    "checkpoints/exp11_reflection_crt_fp32_seed42.pt", map_location="cpu"
)
assert model.head.weight is model.emb.weight  # Weight tying preserved!
print("Loaded variant:", meta.get("variant"), "seed:", meta.get("seed"))
```

---

## 2. Strict Greedy Evaluation (Zero Gold Intermediates!)

In `exp9`, models sometimes received intermediate `# out:` state hints inside evaluation inputs—which makes multi-step tracking artificially easy. In `wreath_v12`, **every primary sequence metric uses strict greedy autoregressive decoding** (`generate_greedy` in [../wreath_v12/model.py](../wreath_v12/model.py) and `eval_state_tracking_greedy` in [../wreath_v12/eval_utils.py](../wreath_v12/eval_utils.py)):

- Before running a single forward pass, `assert_clean_eval_prompt` calls `assert_no_gold_intermediates` to verify the prompt contains **zero** `# out:` gold intermediate states (only the final `# out:` trigger at the very end).
- `generate_greedy` loops `for _ in range(max_new_tokens):`, takes `logits[:, -1, :].argmax(dim=-1)`, appends the predicted token, and feeds the sequence back into the model until `<EOS>` or `max_new_tokens`.
- `tests/test_greedy_and_no_leakage.py` also proves **batched == unbatched parity** (evaluating sequences in a batch produces the exact same greedy tokens as evaluating them one by one).

---

## 3. Same-Checkpoint Ablations (`tracker_enabled` vs `tracker_disabled`, `snapped` vs `unsnapped`)

How do we know `Hybrid3to1WreathLM` actually uses its Wreath memory (`lin1` Clock + `lin2` Swap) instead of memorizing clues in embeddings or `attn3`? We load **the exact same checkpoint** and toggle two runtime flags on `model.forward(...)`:

- **`tracker_enabled=True` vs `tracker_enabled=False` (`tracker_disabled`):** Disabling the tracker bypasses the Wreath state updates while keeping the rest of the model intact. In `exp11`, accuracy drops from `97.0–100.0%` to **`<= 1.75%`** (`>= +96 pp` gap!). In `exp12`, `64-op` drops from `80.75%` to **`1.25%`**.
- **`snap_chunk=8` (`snapped`) vs `snap_chunk=None` (`unsnapped`):** Checks whether the model learned clean discrete group elements (`O(8)`, `S_3`) rather than relying on post-hoc rounding. In `exp11`, `unsnapped` already matches `snapped` within `0.00–0.25 pp`!

---

## 4. Gradient Flow Partitions (`tests/test_smoke_and_gradients.py`)

When you run `loss.backward()` in the 5-line PyTorch loop, you should check that gradients actually reach the weights you think you're training—and understand why any unused parameters have `grad=None` or `0.0`:

- **`exp11` (`reflection_crt_*`, `76` parameter tensors):** **`61/76` tensors** receive non-zero gradients (`99.28%` of params) when `return_probes=True`. The remaining **`15/76` tensors in `lin2`** are intentionally config-gated off:
  - `13` with `grad=None` (`lin2.clk_out_proj.*`, `lin2.w_clk_*`, `lin2.wreath_*_gate`, because `lin2` is Swap-Only with `C_w=0` and `bound_*_by_gate=False`).
  - `2` with `grad=0.0` (`lin2.alpha_proj.{weight,bias}`, because `wreath_alpha_one=True` locks `alpha = 1.0`).
- **`exp12` (`unified_wreath_mixed_superbpe_op_atomic`, `83` tensors):** **`68/83` active** + the exact same `15/83` config-gated unused tensors in `lin2` (`7` extra active tensors come from `lin1`'s `6` standard DeltaNet heads).

---

## 5. Zero-Leakage & Strictly Local Privacy Audit

- **Zero Data Leakage (`tests/test_greedy_and_no_leakage.py`):**
  - `verify_zero_leakage` confirms `TRAIN_MODULES` (`20` files, `568,082 B`) and `VAL_MODULES` (`4` files, `187,376 B`) are completely disjoint.
  - `assert_disjoint_splits` confirms synthetic training prompts (`max_train_ops <= 12`, `DEFAULT_TRAIN_SEED=101`) never overlap with unseen evaluation horizons (`6/14/32/64/128-op`, `DEFAULT_EVAL_SEEDS`).
- **Privacy & Local-Only Git (`tests/test_privacy_and_artifacts.py`):**
  - Scans repository files to verify **zero** home paths, personal emails, phone numbers, personal names/locations, or 4-octet IPv4 literals appear in `v1.2` files, **zero** binary weights are tracked by git (`.gitignore` ignores `checkpoints/`, `models/`, `*.pt`, `*.safetensors`), and local git identity stays `Manageriii`.
  - All `33/33` unit/safety/adversarial tests (`29` M3 + `4` Tier 5 adversarial regression tests in `tests/test_tier5_adversarial.py`) and `138/138` E2E tests pass (`171/171` total, `0` failed, `0` skipped; see `results/verification_summary.json`).

Ready for a full map of the codebase and 6 hands-on exercises? Continue to [05_code_walkthrough.md](05_code_walkthrough.md).
