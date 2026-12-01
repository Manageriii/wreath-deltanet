# Dual-Gear Wreath-DeltaNet & Recursive Block Diffusion

**Breaking the Precision–Horizon–Expressivity Trilemma in Sub-Quadratic ($`O(N)`$) Sequence Models**

[![DOI (v1.1.0)](https://zenodo.org/badge/DOI/10.5281/zenodo.24564919.svg)](https://doi.org/10.5281/zenodo.24564919)
[![Concept DOI (All Versions)](https://zenodo.org/badge/DOI/10.5281/zenodo.24532886.svg)](https://doi.org/10.5281/zenodo.24532886)
[![Tests: 171/171 Passing](https://img.shields.io/badge/Tests-171%2F171%20Passing-brightgreen.svg)](#reproducing-the-benchmarks-tests--figures)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Hardware: Apple Silicon MPS / CUDA](https://img.shields.io/badge/Hardware-Apple%20Silicon%20%7C%20CUDA-success.svg)](#reproducing-the-benchmarks-tests--figures)

> *Independent open-source research built on a 24 GB Apple Silicon laptop in Finland. All experiments, proofs, multi-seed sweeps, safety tests, beginner study guides, and vector figures are reproducible from scratch with PyTorch + NumPy.*

---

## In Plain English (30-Second Summary)

Fast $`O(N)`$ sequence models (like Mamba and Gated DeltaNet) avoid the quadratic memory explosion of standard Transformers, which makes them great for running long-context AI locally. **The catch:** when you run them in fast 16-bit (BF16) or 8-bit (FP8) arithmetic, they hit a wall:

1. **Forgetting vs. Drifting:** If their memory gently decays over time, they forget exact long-range state (like variable swaps or modular counters). If they remove decay so memory never fades, tiny BF16/FP8 rounding errors pile up every token until the state turns into random noise.
2. **Our Fix (Dual-Gear + Chunk-Boundary Snapping):** Instead of forcing one matrix to do everything, we split memory into two cooperating workers:
   - **Worker 1 (The Tracker):** Tracks discrete permutations (**Swap-Boxes**) and cyclic counters (**Clock-Dials**). Inside each short chunk of $`C`$ tokens, updates stay 100% linear and GPU-parallel. **Only at chunk boundaries**, we snap the tracker back to its nearest exact discrete symmetry—resetting floating-point drift to **strictly zero** forever.
   - **Worker 2 (The Value Memory):** A Gated DeltaNet whose keys and queries rotate inside Worker 1's frame, paired with **Dead-Zone Gates** so thousands of irrelevant filler tokens cannot slowly leak into memory.
3. **What v1.0 & v1.1 Unlocked (Controlled Long-Context Benchmarks):** Trained only at length $`L = 48`$, Dual-Gear Wreath-DeltaNet stays at **100.0% accuracy at $`L = 32{,}768`$ (682× longer!) in BF16**, hits **100.0% at $`L = 16{,}384`$ in 8-bit FP8** across both $`S_5`$ permutations and universal 60-tick Prime-Power CRT clocks ($`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$), and runs **6.3× faster** on Apple Silicon GPU via chunk-parallel scans.
4. **What's New in v1.2 (5-Seed Greedy Autoregressive LMs + Real Python Stdlib):** We moved from synthetic benchmarks into full **3:1 Hybrid Autoregressive LMs** (`wreath_v12/`) evaluated strictly with **greedy decoding** and **zero gold intermediate hints** across 5 independent seeds:
   - **Long-Horizon Breakthrough (`exp11`):** Separating `lin1` into a **Maximal-Torus $`SO(2)^4`$ Clock Gear** (exact commutativity + order-12 closure) and `lin2` into an **Unsigned Swap-Box** ($`O(3) \cap \mathbb{R}_{\ge 0}^{3 \times 3} = S_3`$, preventing state fading while forcing exact `{0, 1}` swaps) pushes 5-seed `128-op` zero-shot accuracy to **87.00% (`FP32`)**, **97.75% (`BF16`)**, and **99.75% (`FP8 sim` via BF16-QAT)** — vs. **1.75%** for matched Gated DeltaNet — and collapses to **`<= 1.75%`** when turning the tracker off inside the exact same checkpoint.
   - **Unified Language + State Discovery (`exp12`):** Training one unified model on **real Python standard-library source code** plus stateful traces shows why tokenization makes or breaks linear-RNN tracking: raw `byte` (`4.75%`) and standard whitespace-split `bpe` (`5.25%`) chop operators apart and fail tracking, while **operator-atomic `SuperBPE`** preserves whole operators and hits **80.75% at `64-op`** (`98.25%` at `6-op`, `97.00%` at `14-op`, `91.50%` at `32-op`) alongside **7.868 unseen Python stdlib byte-PPL** (`+0.191` vs. best DeltaNet `7.677`, and beating pure-stdlib DeltaNet `8.033`).

---

## Visual Overview

### v1.2 Multi-Seed Autoregressive LM & Tokenizer Figures

![Figure 4: v1.2 Multi-Seed Zero-Shot Extrapolation Across FP32, BF16, and Simulated FP8](figures/fig4_v12_long_horizon_multiseed.svg)

![Figure 5: v1.2 Unified Real Python Stdlib + State Tracking Across Tokenizers](figures/fig5_v12_unified_tokenizer_pareto.svg)

### v1.0 & v1.1 Foundation Figures

![Figure 1: Breaking the BF16 & FP8 Precision-Horizon Trilemma](figures/fig1_horizon_scaling_bf16_fp8.svg)

![Figure 2: Apple Silicon MPS Chunk-Size Goldilocks Curve](figures/fig2_mps_chunk_goldilocks.svg)

![Figure 3: v1.1 Prime-Power CRT Universal 60-Tick Dials & 3:1 Hybrid Real Python Stdlib Check](figures/fig3_crt_clock_and_hybrid_lm.svg)

---

## v1.2 Multi-Seed Breakthroughs (`wreath_v12/`, `exp10`–`exp12`)

Every `v1.2` metric below uses **strict token-by-token greedy decoding** (`N = 80` unseen sequences per horizon, zero gold intermediate `# out:` states in prompts) aggregated across **3 seeds (`exp10`)** or **5 seeds (`exp11`, `exp12`: `[42, 123, 2026, 777, 999]`)**, verified by **`171/171` passing automated tests** (`33` unit/safety/privacy/adversarial + `138` opaque-box E2E tests).

### 1. Root-Cause Diagnosis (`exp10`) & Long-Horizon Extrapolation (`exp11`)

In [exp10_decay_root_cause_ablations.py](exp10_decay_root_cause_ablations.py) (`18` variants × `3` seeds), we audited why early hybrid prototypes (`exp9d`) collapsed past 6 operations and found **7 compounding defects** (attention/standard-head shortcuts, contractive `alpha < 1` decay, single-reflection `hb <= 1.14` and `64°` clock caps, `Conv1d` + mid-op token snapping smear, dual-layer interference, and premature regularization). Fixing only one defect at a time stayed weak (`11.25%–29.58%` snapped at `6-op`).

In [exp11_long_horizon_breakthroughs.py](exp11_long_horizon_breakthroughs.py) (`5` seeds, `1,800` steps, variable curriculum $`U\{0..12\}`$, `snap_chunk = 8`), removing shortcuts (`std_alpha_max = 0.45`, sliding `attn_window = 2`) and pairing a dedicated **`lin1` Maximal-Torus $`SO(2)^4`$ Clock Gear** (exact commutativity, $`G^{12} = I`$ closure, and $`(G^4, G^6)`$ anti-subgroup hinge) with a dedicated **`lin2` Unsigned Swap-Box** ($`O(3) \cap \mathbb{R}_{\ge 0}^{3 \times 3} = S_3`$ via `F.relu(-G)`) solved zero-shot extrapolation through `128-op`:

| Variant (`5` seeds, `C = 8` snapped) | `6-op` Whole (%) | `14-op` Whole (%) | `32-op` Whole (%) | `64-op` Whole (%) | `128-op` Whole (%) | Same-Ckpt `disabled` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp9d_baseline_fp32` (`800` steps) | 52.75 ± 22.35 | 10.00 ± 5.99 | 1.75 ± 1.12 | 2.00 ± 1.12 | 1.25 ± 1.53 | — |
| `deltanet_baseline_fp32` (`1,800` steps) | 99.00 ± 1.05 | 47.75 ± 23.58 | 5.00 ± 2.65 | 1.75 ± 1.90 | 1.75 ± 1.43 | `== enabled` |
| **`reflection_crt_fp32`** (`1,800` steps) | **100.00 ± 0.00** | **99.50 ± 1.12** | **99.25 ± 1.68** | **98.25 ± 3.26** | **87.00 ± 26.99** | `<= 1.75%` |
| **`reflection_crt_bf16`** (`1,800` steps) | **100.00 ± 0.00** | **100.00 ± 0.00** | **99.25 ± 1.12** | **97.00 ± 4.89** | **97.75 ± 2.24** | `<= 1.50%` |
| **`reflection_crt_fp8_sim`** *(BF16-QAT)* | **98.50 ± 2.71** | **99.00 ± 1.63** | **98.75 ± 2.80** | **99.00 ± 2.24** | **99.75 ± 0.56** | `<= 1.25%` |

### 2. Unified BPE / SuperBPE + Unseen Real Python Stdlib (`exp12`)

In [exp12_unified_bpe_stdlib.py](exp12_unified_bpe_stdlib.py) (`9` variants × `5` seeds = `45` runs), we trained unified language models on `20` Python stdlib `.py` files (`568,082 B`) mixed with stateful traces, evaluating byte-normalized perplexity on **4 strictly unseen stdlib files** (`difflib`, `statistics`, `csv`, `textwrap` = `187,376 B`, `0` file leakage, `100.0%` lossless tokenizer round-trip) alongside greedy `6–64-op` tracking:

| Variant (`5` seeds, `V = 2048` except `byte` `259`) | Unseen Stdlib `b_ppl` *(lower is better)* | `6-op` (%) | `14-op` (%) | `32-op` (%) | `64-op` (%) | `disabled` `64-op` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `deltanet_pure_stdlib_superbpe` (`400` st) | 8.033 ± 0.062 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `deltanet_mixed_superbpe` (`1,800` st) | 7.677 ± 0.101 | 99.75 | 61.75 | 3.75 | 2.00 ± 1.68 | 2.00 |
| `deltanet_mixed_superbpe_op_atomic` (`1,800` st) | 7.792 ± 0.120 | 100.00 | 74.50 | 3.25 | 2.25 ± 1.63 | 2.25 |
| `unified_wreath_pure_stdlib_superbpe_op_atomic` | **7.311 ± 0.048** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `unified_wreath_pure_state_superbpe_op_atomic` | 918.45 ± 763.45 | 87.25 | 83.25 | 75.25 | 69.50 ± 35.91 | 2.75 |
| **`unified_wreath_mixed_superbpe_op_atomic` (Flagship)** | **7.868 ± 0.234** | **98.25** | **97.00** | **91.50** | **80.75 ± 31.64** | **1.25** |
| `unified_wreath_mixed_superbpe` *(plain SuperBPE)* | **7.510 ± 0.077** | 78.50 | 74.25 | 69.50 | 65.50 ± 47.54 | 1.50 |
| `unified_wreath_mixed_bpe` *(standard BPE)* | 8.294 ± 0.424 | 4.75 | 8.50 | 6.25 | 5.25 ± 3.79 | 1.25 |
| `unified_wreath_mixed_byte` *(raw UTF-8 bytes)* | 13.063 ± 0.680 | 7.00 | 8.75 | 9.75 | 4.75 ± 3.58 | 0.25 |

> **Honest Scope, Outliers & Limitations (`v1.2`):**
> - **Task-matched algebraic priors:** `exp11`/`exp12` use explicit order-12 closure ($`G^{12} = I`$ + $`(G^4, G^6)`$ anti-subgroup hinge), a 3D unsigned permutation penalty ($`S_3`$), newline-boundary snapping, and restricted sliding attention (`attn_window = 2` in `exp11`, `16` in `exp12`). This proves a Wreath-DeltaNet LM *can* hold exact long-horizon finite-group state without hurting real Python code PPL, not yet that an unconstrained foundation model discovers arbitrary unknown group orders or general heap/dict programs on its own.
> - **Small laptop scale:** Compact ~1.7M–2.2M parameter models trained on `568 KB` of Python stdlib + synthetic traces on a 24 GB Apple M4 Pro.
> - **Residual seed outliers:** On `exp11`, `reflection_crt_fp32` `seed=42` dipped to `38.75%` at `128-op` (driving `87.00 ± 26.99%`, while the other 4 seeds scored `97.5%–100.0%`), and `bf16` `seed=2026` dipped to `88.75%` at `64-op`. On `exp12`, flagship `superbpe_op_atomic` `seed=2026` dipped to `25.0%` at `64-op` (other 4 seeds `87.5%–100.0%`), while non-atomic `superbpe` had high seed spread (`± 47.54%`) due to newline/digit merges.
> - **Simulated FP8:** `reflection_crt_fp8_sim` trained under BF16-QAT (`--fp8-from-bf16-qat`) and evaluated/saved via software IEEE FP8 E4M3 quantization (`wreath_v12/quantization.py`), not native H100/B200 FP8 tensor cores.

---

## Technical Overview: The Precision–Horizon–Expressivity Trilemma

Sub-quadratic sequence models (Mamba-2/3, Gated DeltaNet-1/2, DeltaProduct) face three colliding constraints:

1. **Contractive recurrences ($`|\lambda| < 1`$)** stay numerically bounded in BF16/FP8, but collapse into $`\mathrm{TC}^0`$—failing parity, modular clocks ($`\mathbb{Z}_m`$), and non-abelian $`\mathrm{NC}^1`$ permutations ($`S_5`$).
2. **Isometric recurrences ($`|\lambda| = 1`$)** unlock $`\mathrm{NC}^1`$ expressivity in exact arithmetic, yet suffer catastrophic floating-point drift at finite horizons ($`L^* = \Theta(2^p)`$ under Round-to-Nearest; $`L^* = \Theta(2^{2p}/d)`$ under Stochastic Rounding).
3. **Token-level discrete FSMs (NFSM)** eliminate drift, but break intra-chunk linearity (WY/SSD GPU GEMMs) and continuous associative $`O(d^2)`$ key-value memory.

**Dual-Gear Wreath-DeltaNet** resolves all three simultaneously via Krohn-Rhodes semigroup decomposition:
* **Dual-Gear Worker 1 (Orthogonal Group Frame):** Combines signed/unsigned **Swap-Boxes** ($`\ell_4`$ Stiefel valley alignment in v1.0–v1.1; exact unsigned $`O(3) \cap \mathbb{R}_{\ge 0}^{3 \times 3} = S_3`$ in v1.2) with **Prime-Power CRT / Maximal-Torus $`SO(2)^4`$ Clock-Dials**. Evaluated linearly inside chunks of length $`C`$ and snapped *only at chunk or operation boundaries*, yielding provable **$`L^* = \infty`$** drift immunity (Theorem 1).
* **Clean Worker 2 (Wreath-Rotated Multi-Head Gated DeltaNet):** Co-rotates keys and queries in Worker 1's orthogonal prefix frame ($`k_t^{\mathrm{eff}} = U_t^\top k_t`$) with **Dead-Zone Gates** that eliminate distractor leakage and FP8 cross-slot splash.

---

## Foundation Results (v1.0 + v1.1)

| Benchmark | Baseline (BF16 / FP8) | **Dual-Gear Wreath-DeltaNet (Ours)** | Script |
| :--- | :---: | :---: | :--- |
| **Zero-Shot BF16 Extrapolation ($`L = 48 \to 32{,}768`$, 682×)** | 14.4% *(Smooth)* / 62.5% *(GDN)* | **100.0%** *(across ~26,200 distractors)* | [exp1_adaptive_locking.py](exp1_adaptive_locking.py), [exp2_deadzone_gate.py](exp2_deadzone_gate.py) |
| **8-Bit FP8 $`S_5`$ Word Problem ($`L = 16{,}384`$)** | 0.0% *(RTN)* / 2.3% *(Stoch. Round)* | **100.0%** *($`C = 4`$ Chunk-Snapped)* | [exp5_fp8_and_clock_gears.py](exp5_fp8_and_clock_gears.py) |
| **8-Bit FP8 12-Hour Clock & Write-Once ($`L = 8{,}192\text{--}16{,}384`$)** | 40.6% *(Clock)* / 12.5% *(Write-Once)* | **100.0% / 100.0%** | [exp5_fp8_and_clock_gears.py](exp5_fp8_and_clock_gears.py), [exp6_trm_ncm_wreath.py](exp6_trm_ncm_wreath.py) |
| **State-Conditioned Swaps ($`L = 8{,}192`$, Alternating Layers)** | 61.7% *(Standard / Naive 2-Layer)* | **100.0%** *(20% faster training)* | [exp3_conditional_two_layer.py](exp3_conditional_two_layer.py) |
| **2-Hop Chained Conditionals (1 Shared Block, 3 Passes)** | 46.9% *(Pass 1)* | **93.8%** *(Pass 3, +46.9 pts)* | [exp4b_refinement_v2.py](exp4b_refinement_v2.py) |
| **Apple Silicon (MPS) Chunk-Scan Speedup ($`L = 8{,}192`$)** | 2,951 ms *(Sequential)* | **471 ms** *(6.3× faster, 100% acc)* | [bench_gpu_chunks.py](bench_gpu_chunks.py) |
| **v1.1 Universal 60-Tick CRT Clock ($`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$, $`L = 16{,}384`$, 0-reset)** | 0.0% BF16 / 7.8% FP8 *(Unsnapped)* | **100.0% BF16 ($`C = 64`$) & 100.0% FP8 ($`C = 4`$)** *(all 8 moduli $`\bmod\ 2\text{--}60`$)* | [exp7_universal_60tick_dial.py](exp7_universal_60tick_dial.py) |
| **v1.1 3:1 Hybrid Real Python Stdlib LM (4 Unseen Modules)** | Val PPL = 9.897 *(13,853 tok/s)* | **Val PPL = 10.181 → 10.182 snapped** *(+0.001 snap delta, +0.25% params, 13,548 tok/s)* | [exp8_hybrid_text_perplexity.py](exp8_hybrid_text_perplexity.py) |

---

## Where to Read Next

* **[learning/00_start_here.md](learning/00_start_here.md)** — Beginner-friendly PyTorch study guides (`00` through `05`) walking step by step through `exp10`, `exp11`, `exp12`, safety tests, and every module in `wreath_v12/`.
* **[PAPER_DRAFT.md](PAPER_DRAFT.md)** — Full manuscript (v1.2) with Theorems 1–3, proof sketches, architecture diagram, embedded Figures 1–5, complete multi-seed tables, and honest limitations.
* **[LAB_NOTEBOOK.md](LAB_NOTEBOOK.md)** — Chronological research diary logging hypotheses *before* running each experiment, failed ideas, negative findings, and complete ablation tables through v1.2.
* **[wreath_v12/](wreath_v12/)** — Modular PyTorch implementation (`wreath_layer.py`, `model.py`, `quantization.py`, `tokenizer.py`, `stdlib_corpus.py`, `tasks.py`, `eval_utils.py`, `checkpoint.py`).
* **[tests/](tests/)** & **[results/verification_summary.json](results/verification_summary.json)** — `171` automated safety, gradient-flow, zero-leakage, checkpoint ablation, privacy, adversarial, and E2E tests (`results/` also stores all raw `exp7`–`exp12` JSON logs).

---

## Reproducing the Benchmarks, Tests & Figures

```bash
pip install torch numpy pytest tokenizers

# --- v1.2 Multi-Seed Experiments & Verification Suite ---
python3 exp10_decay_root_cause_ablations.py
python3 exp11_long_horizon_breakthroughs.py --steps 1800 --baseline-steps 800 --n-eval 80 --snap-chunk 8 --fp8-from-bf16-qat
python3 exp12_unified_bpe_stdlib.py --steps 1800 --pure-stdlib-steps 400 --n-eval 80 --vocab-size 2048 --seq-len 160 --train-seq-len 128 --snap-chunk 8 --attn-window 16 --std-alpha-max 0.5 --phase1-frac 0.5 --stdlib-every-p2 2 --deltanet-stdlib-every 3 --stdlib-weight 1.0

# Run all 171 safety, adversarial, privacy, and end-to-end tests
python3 -m pytest tests/ --ignore=tests/e2e -v
python3 -m pytest tests/e2e/ -v

# --- v1.0 & v1.1 Foundation Benchmarks ---
python3 exp1_adaptive_locking.py
python3 exp2_deadzone_gate.py
python3 exp3_conditional_two_layer.py
python3 exp4b_refinement_v2.py
python3 exp5_fp8_and_clock_gears.py
python3 exp6_trm_ncm_wreath.py
python3 bench_gpu_chunks.py
python3 stage2/run_block_diffusion_stage2.py
python3 exp7_universal_60tick_dial.py
python3 exp8_hybrid_text_perplexity.py

# Regenerate all 5 vector SVG figures from live JSON results (zero extra dependencies!)
python3 generate_figures.py
```

---

## Citation

If you build upon Dual-Gear Wreath-DeltaNet or the Three-Regime Horizon Scaling Law, please cite the archived Zenodo v1.1.0 record ([10.5281/zenodo.24564919](https://doi.org/10.5281/zenodo.24564919); all-versions Concept DOI: [10.5281/zenodo.24532886](https://doi.org/10.5281/zenodo.24532886)) and **[PAPER_DRAFT.md](PAPER_DRAFT.md)**:

```bibtex
@software{markus_2026_wreath_deltanet,
  author       = {Markus (Manageriii)},
  title        = {Dual-Gear Wreath-DeltaNet \& Recursive Block Diffusion: Breaking the Precision-Horizon-Expressivity Trilemma in Sub-Quadratic Sequence Models},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.1.0},
  doi          = {10.5281/zenodo.24564919},
  url          = {https://doi.org/10.5281/zenodo.24564919}
}
```
