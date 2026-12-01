# Why Linear Trackers Forget (`exp9d` -> `exp10`)

In `v1.1`, standalone Wreath-DeltaNet tracked synthetic states out to `16,384` steps. Yet when `exp9d` plugged Wreath heads into a `3:1` Hybrid Language Model trained on `0..6` operations (`U{0..6}`), accuracy crashed as sequences grew longer:

- **Single-seed `exp9d` (`N=40`, `Wreath (2/8 Active) | +Intermediate`):** `80.0%` at `6-op` (`62.5%` snapped) -> `20.0%` unsnapped / `22.5%` snapped at `14-op` -> **`5.0%`** whole (`42.5%` clock, `15.0%` swaps) at `32-op`.
- **3-seed `exp10` baseline (`A2_exp9d_baseline`, seeds `[42, 123, 2026]`, `N=80`):**
  - Unsnapped: **`47.50 ± 23.85%`** (`6-op`) -> **`9.17 ± 9.46%`** (`14-op`) -> **`3.33 ± 3.61%`** (`32-op`).
  - Snapped (`C=8`): **`29.58 ± 20.32%`** (`6-op`) -> **`6.67 ± 5.20%`** (`14-op`) -> **`2.92 ± 4.02%`** (`32-op`).

Wait—why did `exp9d`'s single seed look like `80% -> 22.5% -> 5%` when the 3-seed mean was even lower (`seed=42` got `70/20/7.5%`, while `seed=2026` got `22.5/2.5/1.25%`)? Because single-seed runs hide variance, **and** `exp9d` had **7 concrete bugs**.

---

## 1. Contractive Forgetting: Why `alpha < 1` Erases Memory

In standard Gated DeltaNet (`sequential_delta_scan` in [../wreath_v12/wreath_layer.py](../wreath_v12/wreath_layer.py)), every token updates a memory matrix `S` of shape `[B, H, d_v, d_k]` (`[B, 8, 24, 24]`):

```python
# Inside a for t in range(T): loop
alpha_t = torch.sigmoid(raw_alpha[:, t])  # strictly < 1.0, e.g. 0.92
S = alpha_t * S + beta_t * torch.outer(v_t - S @ k_t, k_t)
```

Think about what multiplying by `alpha_t = 0.92` does over `32` operations (`32` op steps, or `74` prompt tokens under `OpLevelTokenizer` where each op + `\n` is `2` tokens):
- After `10` steps: `0.92 ** 10 = 0.434` (more than half the signal is gone).
- After `32` steps: `0.92 ** 32 = 0.069` (over `93%` of the initial state `[a, b, c, t]` has faded away!).

That exponential shrink is called **contractive decay**. Standard DeltaNet (`A1_deltanet_inter`) has no exact `1.0` memory shelf, so in `exp10` it collapses to `20.83 ± 3.15%` (`6-op`) -> `5.42 ± 0.72%` (`14-op`) -> `2.08 ± 0.72%` (`32-op`).

---

## 2. The 7 Defects Audited in `exp9d`

By reading `wreath_v12.wreath_layer._MODE_PRESETS["exp9d_baseline"]` (loaded by `WreathConfig.exp9d_baseline()`) in [../wreath_v12/wreath_layer.py](../wreath_v12/wreath_layer.py), we can list all 7 regressions that broke `exp9d`:

1. **Defect 1 — Single Reflection + Gated `hb <= 1.14`:**
   - `exp9d` used `n_reflections=1` and `bound_hb_by_gate=True`.
   - A single Householder reflection `H = I - hb * k @ k^T` with `hb = 2` always has determinant `-1` (a mirror flip). You cannot even represent a 3-element cyclic rotation (`a -> b -> c -> a`, determinant `+1`) with 1 flip—you need **2 flips** (`n_reflections=2`, `G = H2 @ H1`)! Worse, multiplying `hb` by `sigmoid(wreath_swap_gate)` (`~0.57`) capped `hb <= 1.14`, so the matrix wasn't even orthogonal (`G^T G != I`) and shrank the state every swap!
2. **Defect 2 — `64°` Clock Cap:**
   - `exp9d` set `max_clk_angle = 0.5 * pi` (`90°`) and `bound_clk_by_gate=True` (`* tanh(wreath_clk_gate)`), capping single-step clock rotation near `~64°`.
   - On a 12-hour clock (`30°` per hour), `t = (t + 5) % 12` requires **`150°`** (`tasks.py` ticks `dt` in `{1, 2, 5}`, i.e., `30°`, `60°`, `150°`). A `64°` cap makes `+5` (`150°`) mathematically impossible in one step! Fixing `max_clk_angle = 1.15 * pi` (`207°`) and `bound_clk_by_gate=False` unlocks the whole range.
3. **Defect 3 — Contractive `alpha < 1`:**
   - `alpha_deadzone=0.0`, `alpha_deadzone_mode="none"` meant `alpha = sigmoid(...)` never hit `1.0` (`alpha_w = 0.955` mean, `0.00` fraction at exact `1.0`).
4. **Defect 4 — `Conv1d(k=4)` Smear & Token-Level Snapping:**
   - `use_conv_in_wreath=True` and `use_conv_in_gates=True` blurred `4` consecutive tokens together inside Wreath heads—smearing `a, b = b, a` into `t = (t + 5) % 12`! Meanwhile `snap_mode="token"` snapped matrices mid-operation instead of waiting for `\n` (`NL_ID=10`, `snap_mode="op_boundary"`).
5. **Defect 5 — Dual-Layer Wreath Interference:**
   - `alternating_layers=False` put active Wreath heads in **both** `lin1` and `lin2`, so the two layers fought over who held the state.
6. **Defect 6 — Monolithic `Z_12` Dial + Weak/Unmasked Regularizer:**
   - `clock_moduli=(12,)` packed all 12 hours on one `30°`-spaced circle (easy to get stuck in subgroups), without orthogonal or address valleys (`use_ortho_valley=False`, `use_addr_valley=False`), and `reg_mask_pad=False` regularized `<PAD>` tokens while `swap_reg_weight=0.25` was weak.
7. **Defect 7 — Entangled `S`-Matrix, `attn3` Position Encoding & Probe Weighting:**
   - `clock_state_mode="entangled_s"` mixed clock rotations into the same `[24, 24]` matrix as swaps instead of using `dedicated_crt_dials` (`decoupled_clock_channel=True`), while `probe_loss_balancing="per_item"` underweighted long traces.

---

## 3. What `exp10` Tested (18 Variants x 3 Seeds, `N=80`)

[../exp10_decay_root_cause_ablations.py](../exp10_decay_root_cause_ablations.py) trained 18 controlled variants across 3 seeds (`[42, 123, 2026]`) for `800` steps on `U{0..6}` and evaluated strictly with greedy decoding (`results/exp10_decay_root_cause_ablations.json`):

| Variant | What It Tests | Unsnapped `6 / 14 / 32-op` (%) | Snapped `C=8` `6 / 14 / 32-op` (%) |
|---|---|---:|---:|
| `A1_deltanet_inter` | Standard DeltaNet + probes | `20.83 / 5.42 / 2.08` | *N/A* |
| `A2_exp9d_baseline` | `exp9d` config reproduced | `47.50 / 9.17 / 3.33` | `29.58 / 6.67 / 2.92` |
| `B3_add_hb_clk_alpha` | Only fixes 1+2+3 (`hb`, `clk`, `alpha`) | `37.92 / 11.25 / 1.67` | `23.75 / 6.25 / 1.25` |
| `B6_reflection_crt_full` | All 7 fixes combined (800 steps) | `32.92 / 7.92 / 3.75` | `27.92 / 5.83 / 4.17` |
| `C1_loo_hb_capped_1refl` | Leave out Fix 1 (`1` refl, `hb<=1.14`) | `22.50 / 4.58 / 2.08` | `21.67 / 4.17 / 1.67` |
| `C2_loo_clk_capped_64deg` | Leave out Fix 2 (`64°` clock cap) | `19.17 / 5.00 / 2.08` | `18.33 / 4.17 / 0.83` |
| `C3_loo_no_alpha_deadzone` | Leave out Fix 3 (`alpha < 1` decay) | `16.67 / 2.08 / 2.08` | `16.67 / 2.08 / 1.67` |
| `C4_loo_conv_smear_tok_snap` | Leave out Fix 4 (`Conv1d` + token snap) | `26.25 / 4.58 / 1.67` | `21.25 / 3.33 / 1.25` |
| `C5_loo_dual_layer_wreath` | Leave out Fix 5 (dual-layer interference) | `25.00 / 7.08 / 2.50` | `15.83 / 3.33 / 0.83` |
| `C6_loo_weak_reg_no_valley` | Weak reg (`0.01`, step 480) instead of `0.25` | `37.92 / 7.08 / 4.17` | `26.25 / 5.42 / 2.08` |
| `C7_loo_crt_m12_single_dial` | Leave out CRT (`Z_12` instead of `Z_4 x Z_3`) | `13.33 / 1.25 / 3.33` | `11.25 / 2.08 / 2.50` |
| `C8_loo_entangled_s_matrix` | Leave out Fix 7 (`entangled_s`) | `24.58 / 5.42 / 0.83` | `23.33 / 6.25 / 0.83` |
| `D1..D5` (`nope`/`alibi`/`rope_scaled2`/probes) | Attention pos encoding & probe loss variants | `18.75–32.92 / 2.50–5.83 / 0.42–5.00` | `18.33–24.58 / 2.08–5.00 / 1.25–2.92` |

---

## 4. The Honest Negative Finding of `exp10`

Look closely at row `B6_reflection_crt_full`: **even with all 7 fixes turned on, at `800` steps on `U{0..6}`, `B6` only got `32.92%` unsnapped (`27.92%` snapped C8) at `6-op`, `7.92%` (`5.83%`) at `14-op`, and `3.75%` (`4.17%`) at `32-op`!** All 18 short-budget runs stayed weak (`13.33%–37.92%` unsnapped, `11.25%–29.58%` snapped C8 at `6-op`).

Why? `exp10` revealed **two hidden bottlenecks** you could never spot without running the controlled ablations:

1. **The `6/8` Standard Heads + Full-Window `attn3` Shortcut:**
   When `B6` was evaluated with `tracker_disabled` (turning off its Wreath heads!), it *still* scored `23.75 ± 7.81%` on `6-op` (`seed=2026` hit `32.5%` disabled!). Why? On short `U{0..6}` snippets, the `6` standard DeltaNet heads plus full-window `attn3` could memorize short patterns directly without routing state through the Wreath tracker!
2. **Premature Strong Regularization (`reg_w = 0.25` at step 280):**
   Notice `C6_loo_weak_reg_no_valley` (`reg_w = 0.01`, ramped at step `480`) **beat** `B6` (`37.92%` vs `32.92%` unsnapped `6-op`, `4.17%` vs `3.75%` `32-op`)! Why? Slapping a strong magnet penalty onto `lin2` at step `280` **froze unconverged weights** into the wrong permutations before the model learned what `a, b = b, a` / `b, c = c, b` even meant.

Fixing those two discoveries—blocking the `attn3` / standard-head shortcut (`std_alpha_max=0.45`, `attn_window=2`), splitting Clock (`lin1`) and Swap (`lin2`) cleanly, expanding the curriculum (`U{0..12}`, `1800` steps), and waiting for convergence before snapping/locking—is exactly what unlocked `97–100%` extrapolation in [02_long_horizon_breakthroughs_exp11.md](02_long_horizon_breakthroughs_exp11.md).
