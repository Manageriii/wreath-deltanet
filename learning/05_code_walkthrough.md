# Code Walkthrough & Self-Check Exercises (`wreath_v12/`)

Here is your complete map of every module in `wreath_v12/`, the 3 experiment scripts, the test suite, and the verification summary builder—along with exact `[B, L, d]` shapes (`T = L` inside the code) and 6 exercises to verify your mastery.

---

## 1. Module-by-Module Tour of `wreath_v12/`

| File | Key Symbols | Role & Tensor Shapes (`d_model=192`, `n_heads=8`, `d_head=24`) |
|---|---|---|
| [../wreath_v12/__init__.py](../wreath_v12/__init__.py) | `__all__` (`60` exports) | Clean public API exporting M1 (`47`) + M2 (`13`) classes, functions, and constants. |
| [../wreath_v12/quantization.py](../wreath_v12/quantization.py) | `quantize_fp8_e4m3`, `fp8_matmul`, `cast_precision`, `_FP8E4M3STE` | Software IEEE FP8 E4M3 quantization (`max=448.0`, 3 mantissa bits, branchless `torch.where` for CPU/MPS) with Straight-Through Estimator (`STE`) gradients. |
| [../wreath_v12/wreath_layer.py](../wreath_v12/wreath_layer.py) | `WreathConfig`, `WreathLinearLayer` (method `WreathLinearLayer._forward_householder_clk_gear`), `rot2d`, `snap_rot2d_m`, `snap_to_exact_signed_perm`, `snap_to_exact_unsigned_perm`, `snap_to_orthogonal`, `apply_deadzone_gate`, `apply_alpha_gate`, `sequential_delta_scan`, `chunk_parallel_group_scan`, `SwiGLU` | Core linear-attention + Wreath layer. Standard heads use `q, k, v` `[B, T, 8, 24]` and `S` `[B, 8, 24, 24]`. `lin1` Clock Gear builds `4` `2x2` `SO(2)` blocks (`G`, `Uc`: `[B, T, 8, 8]`, `S`: `[B, clk_gear_v_dim=24, clk_gear_dim=8]`). `lin2` Swap-Box builds `2` 3D reflections (`hk`: `[B, T, 8, 2, 3]`, `hb`: `[B, T, 8, 2]`, `G`: `[B, T, 8, 3, 3]`, `S`: `[B, 8, 24, 3]`). |
| [../wreath_v12/model.py](../wreath_v12/model.py) | `Hybrid3to1WreathLM`, `HybridFullAttentionLayer`, `apply_rope` | Stacks `lin0 -> lin1 -> lin2 -> attn3 -> norm_f -> head` (weight-tied to `emb.weight`). Maps `input_ids` `[B, T]` -> `x` `[B, T, 192]` -> `logits` `[B, T, V]` (`V=23` or `2048`/`259`). Provides `generate_greedy` and `get_gate_stats`. |
| [../wreath_v12/tasks.py](../wreath_v12/tasks.py) | `OpLevelTokenizer`, `VOCAB_SIZE` (`23`), `NL_ID` (`10`), `OUT_ID` (`7`), `sample_varlen_state_batch`, `build_state_tracking_dataset`, `assert_no_gold_intermediates`, `assert_disjoint_splits` | Generates `(a, b, c, t)` state-tracking traces with disjoint train/eval seeds (`DEFAULT_TRAIN_SEED=101` vs `DEFAULT_EVAL_SEEDS`) and zero-gold-intermediate assertions. |
| [../wreath_v12/eval_utils.py](../wreath_v12/eval_utils.py) | `assert_clean_eval_prompt`, `eval_state_tracking_greedy`, `eval_text_ppl`, `aggregate_seed_metrics` | Runs strict greedy evaluation (`whole_exact`, `swaps_abc`, `clock_t`, `per_op`), computes `byte_normalized_ppl`, `bpb`, `token_ppl`, and aggregates `mean`/`std`/`min`/`max` across seeds. |
| [../wreath_v12/checkpoint.py](../wreath_v12/checkpoint.py) | `save_checkpoint`, `load_checkpoint`, `load_model_from_checkpoint` | Saves `.pt` + `.json` sidecars with privacy guard (`_assert_privacy_clean`), loads safely with `weights_only=True`, and re-ties `model.head.weight = model.emb.weight`. |
| [../wreath_v12/tokenizer.py](../wreath_v12/tokenizer.py) | `UnifiedTokenizer`, `ATOMIC_RE`, `VALID_MODES`, `MULTI_CHAR_ATOMICS`, `SINGLE_CHAR_ATOMICS` | Lossless `ByteLevel` tokenizer supporting `byte`, `bpe`, `superbpe`, and `superbpe_op_atomic`, plus `.save()` / `.load()`. |
| [../wreath_v12/stdlib_corpus.py](../wreath_v12/stdlib_corpus.py) | `TRAIN_MODULES`, `VAL_MODULES`, `load_stdlib_split`, `verify_zero_leakage` | Loads `20` training `.py` files (`568,082 B`) and `4` unseen validation `.py` files (`187,376 B`) with strict zero-leakage checks. |

---

## 2. Experiment, Verification & Test Files

- **Experiment Scripts:**
  - [../exp10_decay_root_cause_ablations.py](../exp10_decay_root_cause_ablations.py) (`18` variants x `3` seeds, root-cause ablations -> `results/exp10_decay_root_cause_ablations.json`).
  - [../exp11_long_horizon_breakthroughs.py](../exp11_long_horizon_breakthroughs.py) (`5` variants x `5` seeds, `6/14/32/64/128-op` in `FP32`/`BF16`/`FP8` -> `results/exp11_long_horizon_breakthroughs.json`).
  - [../exp12_unified_bpe_stdlib.py](../exp12_unified_bpe_stdlib.py) (`9` variants x `5` seeds, unified BPE/SuperBPE + Python stdlib -> `results/exp12_unified_bpe_stdlib.json`).
- **Verification & Tests:**
  - [../scripts/build_verification_summary.py](../scripts/build_verification_summary.py) -> produces [../results/verification_summary.json](../results/verification_summary.json).
  - `tests/test_smoke_and_gradients.py` (`11` tests), `tests/test_greedy_and_no_leakage.py` (`8` tests), `tests/test_checkpoints_and_ablations.py` (`6` tests), `tests/test_privacy_and_artifacts.py` (`4` tests), and `tests/test_tier5_adversarial.py` (`4` Tier 5 adversarial regression tests) — **`33/33` pass** (plus **`138/138`** end-to-end tests in `tests/e2e/` = **`171/171` total**).

---

## 3. Six Hands-On Self-Check Exercises

Try answering each question first before checking the answers below!

1. **Shape Check:** In `lin2`, `w_hh_k` is an `nn.Linear(192, 8 * 2 * 3)` layer. What is the output shape after `.view(B, T, 8, 2, 3)` when `B=4, T=32`?
2. **Dead-Zone Math:** Look at `torch.clamp((torch.sigmoid(u) - 0.05) / 0.90, 0.0, 1.0)`. What is the output when `sigmoid(u) = 0.03`? What when `sigmoid(u) = 0.97`?
3. **Householder Reflections:** Why does `exp11` use `n_reflections = 2` (`G = H2 @ H1`) instead of `n_reflections = 1`?
4. **Prime-Power CRT:** In `Z_4 x Z_3`, if a clock starts at `t = 5`, what are `(5 % 4, 5 % 3)`? If we tick `+4`, what are the new `(mod 4, mod 3)` angles, and why is `Z_4 x Z_3` better for FP8 than `Z_12`?
5. **SuperBPE vs `superbpe_op_atomic`:** Why did plain `superbpe` get `65.50 ± 47.54%` at `64-op` while `superbpe_op_atomic` jumped to `80.75%` (`91.50%` at `32-op`)?
6. **Gradient Partition:** Why do `15` out of `76` parameter tensors in `exp11` (`reflection_crt_fp32`) intentionally have `None` or `0.0` gradients in `lin2`?

<details>
<summary>Click to Reveal Answers</summary>

1. **`[4, 32, 8, 2, 3]`** (`B=4` sequences, `T=32` tokens, `8` swap heads, `2` Householder reflections per head, `3`-dim mirror normal vector `k`).
2. When `sigmoid(u) = 0.03`: `(0.03 - 0.05) / 0.90 = -0.0222` -> clamped to **exact `0.0`**. When `sigmoid(u) = 0.97`: `(0.97 - 0.05) / 0.90 = 1.0222` -> clamped to **exact `1.0`**. No leaky faucet!
3. A single Householder reflection always has $`\det(H) = -1`$ (a mirror flip), so it cannot represent a 3-cycle permutation (`a -> b -> c -> a`, which has $`\det = +1`$). Two reflections (`H2 @ H1`) cover all of $`O(3)`$, including both swaps and 3-cycles.
4. `5 % 4 = 1`, `5 % 3 = 2`. After `+4`: `(5 + 4) % 4 = 1` (`90°` unchanged on `Z_4`) and `(5 + 4) % 3 = 0` (`0°` on `Z_3`), uniquely encoding `(1, 0) -> 9`! Splitting into `90°` (`Z_4`) and `120°` (`Z_3`) keeps ticks `3x–4x` farther apart than `Z_12`'s `30°` ticks, surviving coarse 3-bit FP8 rounding.
5. Plain `superbpe` merged digits, commas, and newlines into `19` different `\n`-containing tokens, scrambling operation-boundary snapping (`op_boundary`). `superbpe_op_atomic` uses `ATOMIC_RE` to preserve every state-tracking operator and `\n` (`1` newline token) while keeping `2.6952 B/tok` compression on Python stdlib.
6. In `exp11`, `lin2` is a Swap-Only layer (`C_w = 0`, `bound_*_by_gate = False`, `wreath_alpha_one = True`), so its `13` clock/gate parameters are unused (`grad=None`) and its `2` `alpha_proj` weights are bypassed (`grad=0.0`).

</details>
