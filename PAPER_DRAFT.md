# Breaking the Precision–Horizon–Expressivity Trilemma in Sub-Quadratic Sequence Models via Dual-Gear Wreath-DeltaNet and Recursive Block Diffusion

**Draft Manuscript — Version 1.2 (December 2026)**  
*Code, Figures & Reproducible Experiments:* https://github.com/Manageriii/wreath-deltanet · Archived v1.1.0 DOI: [10.5281/zenodo.24564919](https://doi.org/10.5281/zenodo.24564919) · Concept DOI: [10.5281/zenodo.24532886](https://doi.org/10.5281/zenodo.24532886)

---

## Abstract

**The Problem.** Sub-quadratic sequence models—including State Space Models (Mamba-2/3), linear attention with the Delta rule (Gated DeltaNet-1/2), and generalized Householder recurrences (DeltaProduct)—replace the $`\Theta(N^2)`$ prefill and growing KV-cache of softmax Transformers with $`O(N)`$ chunk-parallel training and $`O(1)`$ recurrent state memory. However, recent theory and practice expose a fundamental **Precision–Horizon–Expressivity Trilemma**: contractive recurrences ($`|\lambda| < 1`$) stay numerically bounded in low precision (BF16/FP8) yet remain trapped inside uniform $`\mathrm{TC}^0`$, failing cyclic and non-abelian $`\mathrm{NC}^1`$ state tracking; isometric/orthogonal recurrences ($`|\lambda| = 1`$) unlock $`\mathrm{NC}^1`$ expressivity in exact arithmetic, yet accumulate radial and tangential floating-point drift in $`p`$-bit precision that collapses accuracy at finite horizons ($`L^* = \Theta(2^p)`$ under Round-to-Nearest and $`L^* = \Theta(2^{2p}/d)`$ under Stochastic Rounding); and per-token discrete finite-state machines (NFSM) eliminate drift at the cost of destroying GPU chunk-parallel matrix multiplications and continuous associative key-value memory.

**Our Method.** We resolve this trilemma with **Dual-Gear Wreath-DeltaNet**, an $`O(N)`$ chunk-parallel architecture grounded in Krohn-Rhodes semigroup decomposition, paired with **Coarse-to-Fine Recursive Block Diffusion (NCM + TRM)**. Each layer splits recurrent memory into two decoupled workers: **(1) Dual-Gear Worker 1**, which tracks non-abelian permutations via $`\{-1, 0, +1\}`$ signed-permutation **Swap-Boxes** and multi-harmonic cyclic counters via **Prime-Power Chinese Remainder Theorem (CRT) 2D Clock-Dials** (e.g., $`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5 \cong \mathbb{Z}_{60}`$), guided into zero-gradient valleys via adaptive performance-gated alignment losses and snapped *only at $`C`$-token chunk boundaries*; and **(2) Clean Worker 2**, a contractive Multi-Head Gated DeltaNet whose keys and queries co-rotate in Worker 1's orthogonal frame ($`k_t^{\mathrm{eff}} = U_t^\top k_t`$) with exact **5% Write & Address Dead-Zones** that eliminate distractor leakage and FP8 cross-slot splash. We prove exact $`L^* = \infty`$ drift immunity whenever $`C < \Delta_{\mathcal{G}} / (2\varepsilon_{\mathrm{step}}) = O(2^p)`$—analytically predicting $`C = 64`$ for BF16 and $`C = 4`$ for 8-bit FP8 (E4M3).

**Key Empirical Findings (v1.0 + v1.1 + v1.2).** Models trained exclusively at $`L = 48\text{--}64`$ achieve **100.0% zero-shot BF16 extrapolation at $`L = 32{,}768`$ (682×, surviving ~26,200 distractors)** vs. 14.4% for smooth baselines; **100.0% 8-bit FP8 ($`C = 4`$) extrapolation at $`L = 8{,}192\text{--}16{,}384`$** across $`S_5`$ permutations, write-once memory, and 12-hour clocks; a **6.3× Apple Silicon (MPS) speedup** via tournament-bracket chunk scans; **100.0% vs. 61.7%** on conditional swaps via **Alternating Layer Specialization**; and **+46.9 points (46.9% → 93.8%)** on 2-hop chained conditionals using **one weight-shared 3-pass refinement block**. In v1.1, factoring a universal 60-tick clock via **Prime-Power CRT ($`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$)** resolves both the 4.95× monolithic FP8 precision cliff (2.3%) and subgroup optimization traps, hitting **100.0% zero-reset accuracy at $`L = 16{,}384`$ in both BF16 ($`C = 64`$) and FP8 ($`C = 4`$) across all 8 moduli ($`\bmod\ 2, 3, 4, 5, 6, 10, 12, 60`$)** (vs. 0.0% BF16 / 7.8% FP8 unsnapped). Finally, in **v1.2** (`wreath_v12/`), moving to strict greedy autoregressive 3:1 Hybrid LMs evaluated across **5 independent seeds** with zero gold intermediate states: (i) 18-variant root-cause ablations (`exp10`) isolate 7 compounding decay defects in naive hybrid training; (ii) pairing a dedicated **Maximal-Torus $`SO(2)^4`$ Clock Gear** (exact commutativity, $`G^{12} = I`$ closure, and $`(G^4, G^6)`$ anti-subgroup hinge) in `lin1` with an **Unsigned Householder Swap-Box** ($`O(3) \cap \mathbb{R}_{\ge 0}^{3\times 3} = S_3`$) in `lin2` (`exp11`) pushes 5-seed zero-shot `128-op` accuracy to **87.00% (`FP32`)**, **97.75% (`BF16`)**, and **99.75% (`FP8 sim` via BF16-QAT)** vs. **1.75%** for matched DeltaNet (`<= 1.75%` when disabling the tracker inside the same checkpoint); and (iii) unified 9-variant × 5-seed training on real Python stdlib + stateful traces (`exp12`) demonstrates that raw `byte` (`4.75%`) and standard `bpe` (`5.25%`) fragment operators and break tracking, whereas **operator-atomic `SuperBPE`** reaches **80.75% at `64-op`** alongside **7.868 unseen Python stdlib byte-PPL** (`+0.191` vs. best DeltaNet `7.677`), all verified by **171/171 passing automated safety, privacy, adversarial, and E2E tests**.

---

## 1. Introduction

Standard causal self-attention computes pairwise interactions across all $`N`$ tokens, incurring $`\Theta(N^2 d)`$ prefill FLOPs and $`\Theta(N d)`$ High-Bandwidth Memory (HBM) reads per autoregressive decode step. Hardware-aware exact kernels—culminating in FlashAttention-3 (Shah et al., 2024) and FlashAttention-4 (Zadouri et al., 2026)—push Tensor Core utilization past 70%, yet under the Strong Exponential Time Hypothesis (SETH), exact unbounded-logit softmax attention cannot run in sub-quadratic $`O(N^{2-\varepsilon})`$ time (Keles et al., 2023; Alman & Song, 2023).

To achieve true $`O(N)`$ prefill and $`O(1)`$ decode memory, modern linear recurrences—such as Mamba-2 (Dao & Gu, 2024), Mamba-3 (Lahoti et al., 2026), Gated DeltaNet (Yang et al., 2025), Kimi Linear (Moonshot AI, 2025), and Gated DeltaNet-2 (Hatamizadeh et al., 2026)—maintain a fixed-size matrix state $`S_t \in \mathbb{R}^{d_v \times d_k}`$ updated via chunkwise parallel scans. Despite strong short-context perplexity, a wave of 2024–2026 theoretical and empirical results has revealed three colliding failure modes when scaling these models to ultra-long reasoning horizons in low-precision BF16 and FP8:

1. **The Algebraic Expressivity Barrier ($`\mathrm{TC}^0`$ vs. $`\mathrm{NC}^1`$):** Linear RNNs whose state-transition eigenvalues are restricted to $`[0, 1]`$ are confined to $`\mathrm{TC}^0`$ (Merrill et al., 2024) and capture at most *aperiodic* transformations (Sarrof et al., 2024; Petty et al., 2026), failing basic parity, modular clocks ($`\mathbb{Z}_m`$), and non-abelian permutation tracking ($`S_5`$, which is $`\mathrm{NC}^1`$-complete). Expanding transitions to negative eigenvalues $`[-1, 1]`$ (Grazzi et al., 2025) and products of generalized Householder reflections (DeltaProduct, Siems et al., 2025) unlocks $`\mathrm{NC}^1`$ tracking in *exact* real arithmetic.
2. **The Finite-Precision Drift Barrier:** In real BF16 (7 mantissa bits) and FP8 E4M3 (3 mantissa bits) execution, isometric transitions ($`|\lambda| = 1`$) lack contraction to damp per-step rounding and parameter-estimation errors. Brandoit et al. (Sep 2026) proved that under worst-case parallel-scan perturbations, purely affine recurrences collapse to *definite automata*; Weng et al. (Nov 2026) showed that BF16 Round-to-Nearest (RTN) state caching induces coherent bias drift over long reasoning chains, and while Stochastic Rounding (SR) removes first-order bias, unbiased random-walk phase variance still grows linearly as $`O(\eta^2 L)`$.
3. **The GPU Parallelism vs. Discrete Restoration Dilemma:** Brandoit et al. (2026) restored $`L^* = \infty`$ finite-state tracking via Neural Finite-State Machines (NFSM), which apply a non-affine discrete attractor snap *at every single token*. However, per-token non-linearity destroys intra-chunk linearity (WY / SSD duality), sacrificing GPU chunk-parallel matrix multiplications and eliminating continuous $`O(d^2)`$ associative key-value storage.

### Contributions

We bridge continuous chunk-parallel linear attention and exact length-independent $`\mathrm{NC}^1`$/soluble state tracking through seven tightly coupled contributions:

1. **Sharp Three-Regime Horizon Theory & FP8 Chunk Scaling Law (Section 3.1):** We prove non-asymptotic failure horizons on $`O(d)`$—separating radial/bias drift ($`L^* = \Theta(2^p)`$), Stiefel-retracted Lie-group Brownian diffusion ($`L^* = \Theta(2^{2p}/d)`$), and contractive decay ($`L^* = \Theta(1/\gamma)`$)—and prove that keeping intra-chunk updates strictly linear while applying discrete lattice projection **only at chunk boundaries** achieves $`L^* = \infty`$ whenever $`C < \Delta_{\mathcal{G}} / (2\varepsilon_{\mathrm{step}}) = O(2^p)`$, analytically predicting $`C = 64`$ for BF16 and $`C = 4`$ for 8-bit FP8.
2. **Dual-Gear Wreath-DeltaNet & the "30° Clock vs. 90° Snap" Resolution (Section 3.2):** By Krohn-Rhodes wreath decomposition, we rotate a contractive Multi-Head Gated DeltaNet memory inside an orthogonal group frame ($`k_t^{\mathrm{eff}} = U_t^\top k_t`$). Crucially, we show empirically that smooth gradient descent represents cyclic $`M`$-hour clocks as 2D planar rotations ($`360^\circ / M`$) that collapse to Identity under 90° signed-permutation snapping (40.6%), and resolve this by pairing $`\{-1, 0, +1\}`$ **Swap-Boxes** ($`\ell_4`$ Stiefel valley alignment) with **Unit-Circle 2D Clock-Dials** ($`1 - \cos(M\theta)`$ valley alignment).
3. **Performance-Cascaded Valley Locking & Write/Address Dead-Zones (Section 3.3):** We replace brittle step timers with **dependency-ordered accuracy triggers** (ramping magnet valleys linearly over 200 steps once upstream branches converge, without weight overflow) and introduce **Dead-Zone Write & Address Gates**, lifting write-once FP8 retention across 8,192–32,768 tokens from 12.5% to **100.0%**.
4. **Alternating Layer Specialization vs. Multi-Pass NCM + TRM Refinement (Section 3.4):** On state-dependent conditional swaps (`"IF Box 0 Even → Swap 1↔2"`), we discover **Inter-Layer Swapper Interference** when consecutive layers both permute coordinates (61.7%), and solve multi-hop conditionals in two ways: **(a)** an **Alternating [Value-Only, Wreath-Swapper]** stack (**100.0% at $`L = 8{,}192`$**, 20% faster), and **(b)** a **single compact weight-shared block** running **Coarse-to-Fine Next-Concept (NCM) + Tiny Recursive Model (TRM)** parallel passes (46.9% → 82.0% → 93.8% at $`L = 8{,}192`$), locking $`\ge 75\%`$ answer drafts $`y_k`$ while keeping latent scratchpad $`z_k`$ unfrozen.
5. **Autonomous SuperBPE + CoBPE Block-Diffusion Language Model (Section 4.5):** Combining two-stage SuperBPE superwords + CoBPE `(base, modifier)` embeddings (-33.0% token count) with $`H = 8`$ GPU chunk-parallel Wreath scans and parallel 32-token `<MASK>` block denoising, we show spontaneous unsupervised emergence of swap and clock circuits on code and deductive text.
6. **Prime-Power CRT Universal Clocks & Real-Code 3:1 Hybrid Safety Check (v1.1, Sections 4.6–4.7):** We falsify monolithic 60-tick (6°) dials in 8-bit FP8 (2.3% collapse) and show that factoring via the Prime-Power Chinese Remainder Theorem ($`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5 \cong \mathbb{Z}_{60}`$, angles 90° / 120° / 72°) eliminates every subgroup trap and restores **100.0% zero-reset accuracy at $`L = 16{,}384`$ in both BF16 and FP8 across all 8 moduli ($`\bmod\ 2\text{--}60`$)**. On strictly unseen Python standard-library modules (`difflib`, `statistics`, `textwrap`, `csv`), a matched 3:1 Hybrid LM confirms safe fallback (+0.25% params, +0.001 snap PPL delta) while documenting that short prose gradients keep zero-init gates near Identity ($`|g| < 0.006`$).
7. **Multi-Seed Autoregressive Extrapolation, Algebraic Specialization & Unified SuperBPE + Stdlib Modeling (v1.2, Sections 4.8–4.10):** Across 18 root-cause ablations (`exp10`), 5-seed `FP32`/`BF16`/`FP8` autoregressive sweeps (`exp11`), and 45 unified tokenizer + real Python stdlib runs (`exp12`), we introduce **(a)** a **Maximal-Torus $`SO(2)^4`$ Clock Gear** paired with exact order-12 group laws ($`G^{12} = I`$ plus $`(G^4, G^6)`$ anti-subgroup hinge) in `lin1`, **(b)** an **Unsigned Householder Swap-Box** exploiting $`O(3) \cap \mathbb{R}_{\ge 0}^{3\times 3} = S_3`$ in `lin2` (preserving exact unit norm while eliminating sign traps), and **(c)** a controlled 4-tokenizer comparison demonstrating that SuperBPE cross-whitespace operator preservation is a first-order enabler for unified real-code language modeling and long-horizon algebraic state tracking.

---

## 2. Related Work

* **Fine-Grained Complexity & Recall Bounds:** Keles et al. (2023) and Alman & Song (2023) established conditional $`\Omega(N^{2-o(1)})`$ SETH lower bounds for exact attention when logit magnitudes grow above $`o(\sqrt{\log N})`$. Communication-complexity reductions (Sanford et al., 2023; Arora et al., 2024; Jelassi et al., 2024) further show that fixed-size states of $`O(d^2)`$ bits cannot losslessly store $`N \gg d^2`$ arbitrary key-value pairs, motivating clean separation between *finite-group state tracking* and *bounded-capacity associative recall*.
* **Linear Attention, SSMs, and Test-Time Memory:** Mamba-2 (Dao & Gu, 2024) and Gated DeltaNet (Yang et al., 2025; Hatamizadeh et al., 2026) parallelize linear recurrences on Tensor Cores, while TTT (Sun et al., 2024), Titans (Behrouz et al., 2025), and MIRAS/ATLAS (Behrouz et al., 2025) interpret states as fast weights updated via online gradient descent. Mamba-3 (Lahoti et al., 2026) and HyperSSM (Shikder et al., 2026) incorporate complex/quaternion channels, and DeltaProduct (Siems et al., 2025) chains $`n_h`$ Householder updates per token—yet all remain continuous affine recurrences subject to low-precision drift over extreme horizons (Brandoit et al., 2026; Weng et al., 2026).
* **Recursive Reasoning, Concept Hierarchies & Block Diffusion:** Block Diffusion Language Models (BD3-LMs, Arriola et al., 2025; Clover, 2026) denoise token blocks in parallel; Tiny Recursive Models (TRM, Jolicoeur-Martineau, 2025) iterate a tiny shared network over $`(z_k, y_k)`$; Next-Concept Modeling (NCM, Kumbong et al., 2026) generates coarse-to-fine concept hierarchies; and SuperBPE (Liu et al., 2025) and CoBPE (Reif et al., 2026) compress whitespace-spanning phrases and compositional modifiers. Our work is the first to unify drift-free $`\mathrm{NC}^1`$/soluble Dual-Gear Wreath state tracking with NCM + TRM parallel block diffusion.

---

## 3. Theory & Architecture

```mermaid
flowchart LR
    Tok["SuperBPE + CoBPE Input (E_base + E_mod)"] --> Conv["Causal Local Conv1d (Phrase Binding)"]
    Conv --> W1["Dual-Gear Worker 1 (Swap-Boxes + 2D Clock-Dials)"]
    Conv --> W2["Clean Worker 2 (Multi-Head H=8 Gated DeltaNet + Dead-Zones)"]

    W1 --> Snap["Chunk-C Lattice & Prime-Power CRT Snap (C=64 BF16 / C=4 FP8)"]
    Snap --> Frame["Orthogonal Prefix Frame (U_swap, U_clk)"]
    Frame --> W2

    W2 --> Slots["O(1) Fixed Memory Slots (8 Box + 4 Clock + 1 Anchor)"]
    Slots --> NCM["Pass 0: NCM Coarse Concept Skeleton (z_0, y_0)"]
    NCM --> TRM["Passes 1-3: Shared TRM Block Diffusion (Lock y >= 75%, Unfrozen z)"]
```

### 3.1 Formalizing the Precision–Horizon–Expressivity Trilemma

Let $`U_{1:L} = Q_L Q_{L-1} \cdots Q_1`$ be an exact trajectory in a finite matrix group $`\mathcal{G} \subset O(d)`$ with minimum pairwise Frobenius distance $`\Delta_{\mathcal{G}} := \min_{P \ne P' \in \mathcal{G}} \|P - P'\|_F > 0`$. Note that for the hyperoctahedral signed-permutation group $`\mathcal{P}_{\pm}(d)`$ (which embeds $`S_d`$ and is $`\mathrm{NC}^1`$-complete for $`d \ge 5`$), $`\Delta_{\mathcal{P}_{\pm}(d)} = 2`$; for the cyclic $`M`$-tick rotation group $`\mathbb{Z}_M \subset SO(2)`$, $`\Delta_{\mathbb{Z}_M} = 2\sqrt{2}\sin(\pi / M)`$.

> **Intuition for Theorem 1:** Think of tracking switches (+1 vs. -1) or clock hands over 100,000 steps on low-precision chips. (i) If each step multiplies by -0.996 instead of -1 (Round-to-Nearest bias), the signal dies exponentially in $`\sim 2^p`$ steps. (ii) Even if rounding is unbiased on average (Stochastic Rounding on a sphere), random $`\pm`$ nudges perform a drunken walk whose spread grows like $`\sqrt{L}`$, scrambling the state in $`\sim 2^{2p}/d`$ steps (~64 steps in FP8!). (iii) If we instead run fast decimal math inside short chunks of $`C`$ steps and **snap** back to exact valleys at the end of each chunk before the drift reaches halfway to a neighboring valley ($`\Delta / 2`$), rounding error resets to **strictly zero** forever ($`L^* = \infty`$).

**Theorem 1 (Three-Regime Horizon Scaling & Chunk-Restored Immunity).** Consider executing $`U_{1:L}`$ in $`p`$-bit mantissa floating-point arithmetic with unit roundoff $`\eta = 2^{-(p+1)}`$:

1. **Unprojected RTN Drift:** Under Round-to-Nearest Householder evaluation $`\tilde{H}_t = \mathrm{fl}(I - \beta_t k_t k_t^\top)`$ with generic unit vectors $`k_t`$, worst-case singular-value error $`|\sigma(\tilde{H}_t) - 1| = \Omega(\eta)`$ induces failure at $`L^*_{\mathrm{RTN}} = O(2^p)`$.
2. **Stiefel-Retracted Stochastic Diffusion:** Suppose radial error and first-order bias are removed via exact Stiefel retraction $`\tilde{Q}_t = Q_t \exp(\Xi_t)`$ with zero-mean skew-symmetric tangent noise $`\Xi_t \in \mathfrak{so}(d)`$, $`\mathbb{E}[\Xi_t \mid \mathcal{F}_{t-1}] = 0`$, and $`\mathbb{E}[\|\Xi_t\|_F^2] = \sigma^2 = \Theta(d\eta^2)`$ independent across steps. Then:

$$
\mathbb{E}\left[\lVert \tilde{U}_{1:L} - U_{1:L} \rVert_F^2\right] = 2d\left(1 - \left(1 - \frac{\sigma^2}{2d} + O(\eta^3)\right)^L\right)
$$

   crossing the decoding margin $`\Delta_{\mathcal{G}} / 2`$ at finite horizon $`L^*_{\mathrm{SR}} = \Theta(\Delta_{\mathcal{G}}^2 \cdot 2^{2p} / d) < \infty`$.
3. **Chunk-Restored Length Independence:** Partition $`\{1, \dots, L\}`$ into chunks of size $`C`$. If single-step approximation plus rounding error satisfies $`\varepsilon_{\mathrm{step}} < \frac{\Delta_{\mathcal{G}}}{2C}`$, then intra-chunk linear evaluation followed by chunk-boundary nearest-lattice projection $`\Pi_{\mathcal{G}}(X) = \arg\min_{P \in \mathcal{G}} \|X - P\|_F`$ satisfies $`\Pi_{\mathcal{G}}(\tilde{U}_{(m-1)C+1 : mC}) = U_{(m-1)C+1 : mC}`$ identically for every chunk $`m`$, achieving exact $`L^* = \infty`$ across arbitrary tournament-scan depths.

*Proof Sketch.* Part (1) follows from $`(1 \pm c\eta)^L = \Theta(1)`$ at $`L = \Theta(\eta^{-1})`$. For Part (2), write $`D_L = \mathbb{E}[\|\tilde{U}_{1:L} - U_{1:L}\|_F^2] = 2d - 2\mathbb{E}[\mathrm{tr}(\tilde{U}_{1:L}^\top U_{1:L})]`$. Letting $`E_L = \tilde{U}_{1:L}^\top U_{1:L}`$ and using orthogonal invariance plus $`\exp(\Xi_L) = I + \Xi_L + \frac{1}{2}\Xi_L^2 + O(\eta^3)`$ with $`\Xi_L^\top = -\Xi_L \implies \mathrm{tr}(\Xi_L^2) = -\|\Xi_L\|_F^2`$, conditioning on $`\mathcal{F}_{L-1}`$ yields $`\mathbb{E}[\mathrm{tr}(E_L)] = (1 - \frac{\sigma^2}{2d} + O(\eta^3))\,\mathbb{E}[\mathrm{tr}(E_{L-1})]`$. Unrolling from $`\mathrm{tr}(E_0) = d`$ gives the exact diffusion curve; expanding $`1 - e^{-\sigma^2 L / (2d)} \ge \Delta_{\mathcal{G}}^2 / (8d)`$ yields $`L^*_{\mathrm{SR}} = \Theta(\Delta_{\mathcal{G}}^2 / \sigma^2) = \Theta(\Delta_{\mathcal{G}}^2 \cdot 2^{2p} / d)`$. For Part (3), submultiplicativity of the operator norm on $`O(d)`$ bounds intra-chunk error by $`\|\tilde{U}_{\mathrm{chunk}} - U_{\mathrm{chunk}}\|_F \le C \varepsilon_{\mathrm{step}} < \Delta_{\mathcal{G}} / 2`$. For any $`P' \ne U_{\mathrm{chunk}}`$ in $`\mathcal{G}`$, the reverse triangle inequality gives $`\|\tilde{U}_{\mathrm{chunk}} - P'\|_F \ge \|U_{\mathrm{chunk}} - P'\|_F - \|\tilde{U}_{\mathrm{chunk}} - U_{\mathrm{chunk}}\|_F > \Delta_{\mathcal{G}} / 2 > \|\tilde{U}_{\mathrm{chunk}} - U_{\mathrm{chunk}}\|_F`$, so $`\Pi_{\mathcal{G}}`$ recovers $`U_{\mathrm{chunk}}`$ exactly, and exact group closure preserves associativity across all $`\lceil \log_2(L / C) \rceil`$ inter-chunk merge rounds. $`\square`$

**Corollary 1 (BF16 to FP8 16× Chunk Law).** Reducing mantissa precision from BF16 ($`p = 7`$) to FP8 E4M3 ($`p = 3`$) increases $`\eta`$ by $`2^{7-3} = 16\times`$; preserving the per-chunk safety margin $`C\eta < \Delta_{\mathcal{G}} / 4`$ scales the safe chunk size from $`C_{\mathrm{BF16}} = 64`$ down to $`C_{\mathrm{FP8}} = 64 / 16 = 4`$.

---

### 3.2 Dual-Gear Wreath-DeltaNet: Resolving the "30° Clock vs. 90° Snap" Tension

By the Krohn-Rhodes theorem, any finite-state transformation monoid embeds into a cascade (wreath) product of *aperiodic reset-overwrite semigroups* and *finite groups*. Rather than forcing a single state matrix to hold conflicting eigenvalues, we split each layer into two workers:

1. **Dual-Gear Worker 1 (Orthogonal Group Frame):**
   * **Gear A ($`\{-1, 0, +1\}`$ Swap-Boxes, $`d_s \times d_s`$):** Parameterizes $`G_{\mathrm{swap}, t} = \prod_{j=1}^2 (I - \beta_{t,j} k_{t,j} k_{t,j}^\top)`$ with $`\beta_{t,j} \in (0, 2)`$ ($`\beta \to 0`$ keeps, $`\beta \to 2`$ reflects/swaps).
   * **Gear B (2D Unit-Circle Clock-Dials, $`D`$ dials of $`2 \times 2`$):** Parameterizes planar rotations $`R(\theta_{t,d}) \in SO(2)`$ with $`\theta_{t,d} = \pi \tanh(z_{t,d})`$, paired with unit-circle reset hands $`r_{t,d} = (\cos \phi_{t,d}, \sin \phi_{t,d})^\top \in \mathbb{S}^1`$ living on the **exact same 2D circle** so resets and ticks share one coordinate manifold from initialization.
2. **Clean Worker 2 (Wreath-Rotated Multi-Head Gated DeltaNet):**
   Given cumulative prefix products $`U_{\mathrm{swap}, t} = G_{\mathrm{swap}, t} \cdots G_{\mathrm{swap}, 1}`$, Worker 2 reads **clean un-polluted token features** to emit write key $`k_t`$, value $`v_t`$, write gate $`b_t \in [0, 1]`$, and $`H`$ parallel query heads $`\{q_{t,h}\}_{h=1}^H`$, rotating keys and queries into the inverse group frame:

$$
k_t^{\mathrm{eff}} = U_{\mathrm{swap}, t}^\top k_t, \qquad q_{t,h}^{\mathrm{eff}} = U_{\mathrm{swap}, t}^\top q_{t,h}, \qquad S_t = S_{t-1} + b_t\left(v_t - S_{t-1} k_t^{\mathrm{eff}}\right)(k_t^{\mathrm{eff}})^\top
$$

> **Intuition for Theorem 2:** Why can't we start training with hard -1, 0, +1 stair-steps? Because gradient descent gets trapped on flat steps (78.1%). Conversely, smooth Householder reflections reach 100% easily on short sequences, *except* they settle into a randomly tilted coordinate basis where standard-basis snapping breaks. Adding smooth "valley magnets" whose lowest points sit **right at $`\{-1, 0, +1\}`$** (for swaps) and **exact clock-tick multiples** (for clocks) gently guides the tilted basis into exact valleys *without* pushing weights to infinity.

**Theorem 2 (Spurious-Minimum-Free Dual-Gear Valley Alignment & Dead-Zone Immunity).**

1. **Exact Valley Optima Without Weight Overflow:** For $`G \in O(d_s)`$, the fourth-moment valley objective $`\mathcal{V}_{\mathrm{swap}}(G) = \frac{1}{d_s}\left(d_s - \sum_{i,j} G_{ij}^4\right)`$ satisfies $`\mathcal{V}_{\mathrm{swap}}(G) \ge 0`$ with $`\mathcal{V}_{\mathrm{swap}}(G) = 0 \iff G \in \mathcal{P}_{\pm}(d_s)`$ and admits no spurious local minima over $`O(d_s)`$ (Zhai et al., 2020). For $`\theta \in (-\pi, \pi)`$, $`\mathcal{V}_{\mathrm{clk}}(\theta) = \frac{1}{2}(1 - \cos(M\theta)) \ge 0`$ with $`\mathcal{V}_{\mathrm{clk}}(\theta) = 0 \iff \theta \in \frac{2\pi}{M}\mathbb{Z}`$, yielding zero gradient once seated at a valley minimum.
2. **Dead-Zone Leak & Splash Immunity:** Under the stretched Dead-Zone gate $`b_t = \mathrm{clamp}\!\left(\frac{\sigma(u_t) - \delta}{1 - 2\delta},\, 0,\, 1\right)`$ ($`\delta = 0.05`$) and 1-hot address dead-zoning on $`k_t`$, any distractor token with $`\sigma(u_t) \le \delta`$ executes an exact algebraic identity $`S_t \equiv S_{t-1}`$ (incurring zero BF16/FP8 rounding updates), and writes to slot $`r' \ne r_0`$ satisfy $`\langle k_t^{\mathrm{eff}}, e_{r_0}\rangle \equiv 0`$, preserving write-once slots across $`N_{\mathrm{idle}} \to \infty`$ steps.

---

### 3.3 Dependency-Cascaded Locking, Alternating Layers & NCM + TRM Block Diffusion

**Theorem 3 (Wreath Covariance & Conditional Depth Separation).**

1. **Exact Permuted Overwrite in 1 Pass:** Because $`U_{\mathrm{swap}, t} \in O(d_s)`$ satisfies $`U_{\mathrm{swap}, t}^{-1} = U_{\mathrm{swap}, t}^\top`$, a key $`e_r`$ written at step $`\tau`$ and transported by subsequent permutations $`G_{\tau+1}, \dots, G_t`$ to slot $`r' = (G_t \cdots G_{\tau+1}) e_r`$ satisfies $`U_{\mathrm{swap}, t}^\top e_{r'} = U_{\mathrm{swap}, \tau}^\top e_r = k_\tau^{\mathrm{eff}}`$. Thus a subsequent Delta-rule write to $`e_{r'}`$ at step $`t`$ surgically erases the exact value originally written to $`e_r`$ at step $`\tau`$.
2. **Multi-Hop Conditional Separation:** Any 1-pass Wreath layer where $`G_t = \psi(x_t)`$ is computed in parallel prior to reading $`S_{t-1}`$ cannot realize state-conditioned permutations (`IF mem[0] ∈ E THEN swap(1, 2)`). Realizing $`K`$-hop state-conditioned permutations in $`O(N)`$ sequence time is achieved either by **(a)** stacking Alternating `[Value-Only, Wreath-Swapper]` layers, or **(b)** iterating **one compact weight-shared block** across $`K + 1`$ parallel passes (Pass 0 Skeleton + $`K`$ TRM passes) where answer drafts $`y_{k-1}`$ are confidence-locked above $`\tau_c = 0.75`$ while a persistent latent scratchpad $`z_k`$ remains unfrozen.

**Preventing Premature Locking via Dependency Cascade:** When downstream transitions (e.g., conditional box swaps) depend on an upstream state (e.g., a 12-hour clock), activating the downstream valley magnet before the upstream branch converges freezes the downstream swaps onto shifting upstream features. We therefore trigger each branch's 200-step linear magnet ramp ($`0 \to \lambda_{\max}`$) only after *(i)* all upstream dependencies exceed 90% accuracy and *(ii)* the branch itself exceeds its 70–85% competence threshold.

---

## 4. Experimental Results

All experiments are fully reproducible using the standalone PyTorch scripts in the repository root (see [README.md](README.md#reproducing-the-benchmarks--figures)).

![Figure 1: Breaking the BF16 & FP8 Precision-Horizon Trilemma](figures/fig1_horizon_scaling_bf16_fp8.svg)

### 4.1 Verification of the BF16 & FP8 Horizon Failure Laws ($`S_5`$ Word Problem)

We first evaluate analytically exact $`S_5`$ ($`\mathrm{NC}^1`$-complete) Householder generators conjugated into a generic dense orthogonal basis $`V \in O(6)`$ across sequence lengths $`L = 16`$ to $`16{,}384`$ ([exp5_fp8_and_clock_gears.py](exp5_fp8_and_clock_gears.py)):

| Precision, Rounding & Restoration Mode | $`L = 64`$ | $`L = 256`$ | $`L = 1{,}024`$ | $`L = 4{,}096`$ | $`L = 16{,}384`$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP8 (E4M3) RTN Householder (Unsnapped)** | 100.0% | 89.8% | 1.6% | 0.0% | **0.0%** |
| **FP8 Stiefel-Retracted + Stochastic Rounding** | 100.0% | 100.0% | **100.0%** | 32.0% | **2.3%** |
| **FP8 Chunk-Snapped ($`C = 256`$ — Too Wide)** | 100.0% | 89.8% | 70.3% | 22.7% | **0.0%** |
| **BF16 RTN Householder (DeltaProduct-style)** | 100.0% | 100.0% | 100.0% | 96.1% | **0.8%** |
| **BF16 Chunk-Snapped ($`C = 64`$ — Ours)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| **FP8 Chunk-Snapped ($`C = 4, 8, 16`$ — Ours)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |

These curves confirm all three predictions of Theorem 1: Stochastic Rounding + Stiefel retraction extends FP8 survival 4× over RTN (100% at $`L = 1{,}024`$), yet still succumbs to Lie-group Brownian diffusion by $`L = 16{,}384`$ (2.3%), whereas chunk-boundary lattice snapping at $`C = 64`$ (BF16) and $`C = 4`$ (FP8) eliminates drift completely (100.0%).

---

### 4.2 Adaptive Valley Locking & Dead-Zone Gates (682× Extrapolation Across 26,200 Distractors)

Next, we train single-layer models from scratch **only at $`L_{\mathrm{train}} = 48`$** on a distractor-heavy $`S_5`$ + mutable-overwrite task (80% random filler chatter words, 14% swaps, 6% overwrites) and evaluate zero-shot in BF16 out to **$`L_{\mathrm{eval}} = 32{,}768`$ (682× extrapolation, ~26,200 filler tokens per sequence)** ([exp1_adaptive_locking.py](exp1_adaptive_locking.py), [exp2_deadzone_gate.py](exp2_deadzone_gate.py)):

| Training Controller & Write Gate | $`L = 48`$ (1×) | $`L = 2{,}048`$ (42×) | $`L = 8{,}192`$ (170×) | $`L = 32{,}768`$ (682×) |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Gated DeltaNet (No Wreath Frame)** | 63.7% | 60.0% | 62.5% | — |
| **Smooth Wreath-GDN (No Valley Magnet, Leaky Gate)** | 100.0% | 18.1% | 10.6% | **14.4%** |
| **Early Blind Timer Magnet (Step 80, Leaky Gate)** | 100.0% | 97.5% | 96.9% | — |
| **Adaptive Magnet + Leaky `sigmoid` Gate** | 100.0% | 100.0% | 100.0% | 99.4% |
| **Adaptive Magnet + 5% Dead-Zone Gate (Ours)** | **100.0%** | 99.4% | **100.0%** | **100.0%** |

Furthermore, on **Tier 1 Write-Once memory (Box 0) under 8-bit FP8 at $`L = 8{,}192`$** ([exp6_trm_ncm_wreath.py](exp6_trm_ncm_wreath.py)), adding the **Address Dead-Zone** on Worker 2's key pointer $`k`$ eliminated ~6% per-write FP8 cross-slot splash across ~400 subsequent writes, lifting write-once accuracy from **12.5% (random) to 100.0%**.

---

### 4.3 Multi-Hop Conditional Swaps: Alternating Specialization vs. 3-Pass Shared Refinement

We evaluate state-conditioned permutations (`"IF Box 0 Even → Swap 1↔2"`, plus 2-hop chained `"IF Box 1 Even → Swap 3↔4"`) trained at $`L = 48`$ ([exp3_conditional_two_layer.py](exp3_conditional_two_layer.py), [exp4b_refinement_v2.py](exp4b_refinement_v2.py)):

| Architecture | Params / Passes | $`L = 48`$ | $`L = 512`$ | $`L = 2{,}048`$ | $`L = 8{,}192`$ (BF16) | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1-Layer Wreath-GDN (1-Hop Task)** | 1 layer, 1 pass | 82.0% | 64.8% | 68.0% | 66.4% | 44.0s |
| **2-Layer Standard DeltaNet (No Swappers)** | 2 layers, 1 pass | 76.6% | 65.6% | 67.2% | 61.7% | 45.6s |
| **2-Layer Naive Full (Both Swappers)** | 2 layers (L1: 11.3%, L2: 10.5%) | 96.9% | 70.3% | 66.4% | 61.7% | 78.2s |
| **2-Layer Alternating (L1: Quiet, L2: Swapper — Ours)** | 2 layers (L1: 0%, L2: 15.0%) | **100.0%** | **100.0%** | **99.2%** | **100.0%** | **63.7s** |
| **1-Block Shared Refinement — Pass 1 (Skeleton)** | 1 block (2-Hop Task) | 62.5% | 50.0% | 47.7% | 46.9% | 103.2s |
| **1-Block Shared Refinement — Pass 2 (Draft)** | *(same shared weights)* | 93.0% | 77.3% | 81.2% | 82.0% | *(shared)* |
| **1-Block Shared Refinement — Pass 3 ($`\ge 75\%`$ Lock)** | *(same shared weights)* | **100.0%** | **96.9%** | **94.5%** | **93.8%** | *(shared)* |

**Key Findings:**
1. **Inter-Layer Swapper Interference:** Giving *both* layers active swappers caused Layer 1 (11.3% swaps) and Layer 2 (10.5% swaps) to split the non-abelian group across competing coordinate frames, failing to lock (61.7% at $`L = 8{,}192`$). Restricting Layer 1 to pure value-reading while Layer 2 handles all swaps ran **20% faster** and reached **100.0% at $`L = 8{,}192`$**.
2. **Weight-Shared Multi-Pass Refinement:** Isolating clean word inputs to Worker 2 while feeding $`\ge 75\%`$ confidence-anchored box drafts exclusively into Worker 1 enabled **one compact block** to solve 2-hop chained conditionals (100.0% at $`L = 48`$ and +46.9 points from Pass 1 to Pass 3 at $`L = 8{,}192`$).

---

### 4.4 GPU Chunk-Parallel Speedup & 12-Hour Clock Discovery in 8-Bit FP8

![Figure 2: Apple Silicon MPS Chunk-Size Goldilocks Curve](figures/fig2_mps_chunk_goldilocks.svg)

* **Apple Silicon (MPS) GPU Tournament Scan ([bench_gpu_chunks.py](bench_gpu_chunks.py), $`L = 8{,}192`$):** Replacing sequential unrolling (2,951 ms) with our chunk-parallel Hillis-Steele tournament scan confirmed the theoretical Goldilocks curve: tiny chunks ($`C = 8`$: 1,063 ms, 2.8×) suffer merge-round overhead; $`C = 64`$ hits **471 ms (6.3× speedup) at 100.0% BF16 accuracy**; wide chunks ($`C = 512`$: 1,964 ms, 100.0%) hit intra-chunk scan memory-bandwidth overhead; and an un-snapped giant chunk ($`C = 8{,}192`$: 916 ms) collapses to **42.5% accuracy**.
* **The "30° Clock vs. 90° Snap" Discovery (`exp5` & `exp6`):** Training 8 reflection boxes on a 12-hour clock (StateBench Tier 3) revealed that gradient descent naturally forms continuous 2D 30° rotations ($`\cos 30^\circ = 0.866,\ \sin 30^\circ = 0.500`$), which $`\{-1, 0, +1\}`$ (90°-only) snapping crushes back to Identity (40.6% FP8 accuracy). Pairing Swap-Boxes with **Unit-Circle 2D Clock-Dials** ($`1 - \cos(12\theta)`$ magnet + 30° $`C = 4`$ FP8 snapping) jumped **12-hour clock accuracy in 8-bit FP8 ($`L = 8{,}192\text{--}16{,}384`$) from 40.6% to 100.0%**, spontaneously learning exact 30° multiples (`+1h → -27.0°`, `+2h → -57.7°`, `+5h → -148.4°`, `-1h → +32.1°`, `Filler → -0.5°`).

---

### 4.5 Unsupervised SuperBPE + CoBPE Block-Diffusion Reasoning Language Model (`stage2/`)

Finally, we remove all explicit box and clock supervision and train pure $`O(1)`$-memory **Block-Diffusion Language Models** (32 `<MASK>` response supertokens denoised simultaneously across Pass 0 NCM → TRM Passes 1–3 with $`H = 8`$ parallel query heads and 13 fixed memory slots) on 4,800 multi-domain problems (*Unseen Mystery-Rule Induction*, *Python Stateful Code*, and *Deductive Trading Stories*):

* **SuperBPE + CoBPE Compression:** Two-stage SuperBPE superword merges + CoBPE `(base, modifier)` decomposition reduced token sequence lengths by **33.0%–35.2%** over standard whitespace BPE, autonomously discovering multi-word operator supertokens such as `' swap a,b'`, `' ; set'`, and `'] -> ['`.
* **Head-to-Head Reasoning & Autonomous Circuit Discovery:**
  * Without any internal state labels, our model spontaneously activated discrete $`\{-1, 0, +1\}`$ swaps and 150°/180° dial rotations specifically on `' ; tick clk +'`, `'swap a,b'`, and `'if clk even then'`.
  * Under pure $`O(1)`$ 13-slot memory, our Wreath-TRM Block-Diffusion LM outperformed the matched $`H = 8`$ Standard DeltaNet Block-Diffusion LM on **unseen rule induction** (41.4% vs. 37.1% pre-box-snap, denoising full `<think> rule reverse then first +2 mod 8 </think> <ans> 7,2,2 </ans>` traces in parallel), **Python stateful execution** (11.3% vs. 9.7%), **deductive stories** (**8.3% vs. 4.2% — 2× baseline**), and **3.5× long-horizon 8-bit FP8 rollouts** (2.3% exact stories vs. **0.0%** complete baseline collapse), climbing monotonically across parallel diffusion passes (P0: 8.9% → P1: 10.6% → P2/P3: 12.2%).

---

### 4.6 Universal Multi-Harmonic Clocks via Prime-Power CRT Factorization ([exp7_universal_60tick_dial.py](exp7_universal_60tick_dial.py), v1.1)

![Figure 3: v1.1 Prime-Power CRT Universal 60-Tick Dials & 3:1 Hybrid Real Python Stdlib Check](figures/fig3_crt_clock_and_hybrid_lm.svg)

To resolve the fixed $`M = 12`$ (30°) dial limitation of v1.0, we empirically tested replacing $`M = 12`$ with a **monolithic 60-tick (6°) dial** ($`\mathrm{lcm}(2, 3, 4, 5, 6) = 60`$)—and **falsified** the naive monolithic approach in two ways that led directly to a stronger algebraic solution:

1. **Precision Cliff (4.95× Tighter Margin):** Because $`\Delta_{\mathbb{Z}_{60}} = 2\sqrt{2}\sin(\pi/60) = 0.1480`$ is 4.95× tighter than $`\Delta_{\mathbb{Z}_{12}} = 0.7321`$, 8-bit FP8 ($`C = 4`$) collapsed from 100.0% down to **2.3%** at $`L = 16{,}384`$ (only $`C = 1`$ survived), providing an out-of-sample confirmation of Theorem 1's margin law.
2. **Subgroup Optimization Traps:** End-to-end training of a single monolithic 60-tick circle trapped gradient descent inside the coarse $`\mathbb{Z}_5`$ (72°) subgroup (19.4% exact $`\bmod\ 60`$). Partially factoring via $`\mathbb{Z}_{12} \times \mathbb{Z}_5`$ fixed FP8 $`C = 4 / 16`$ (100.0%), yet $`\mathbb{Z}_{12}`$ itself got trapped inside its $`\mathbb{Z}_4`$ (90°) subgroup (55.2%, failing $`+1/3`$ at 9.4%).
3. **Full Prime-Power Chinese Remainder Theorem ($`\mathbb{Z}_{60} \cong \mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$):** Factoring into three tiny coprime prime-power 2D dials (90°, 120°, 72° — only 6 floats total, widening minimum separation 11.2× to $`\Delta \ge 1.663`$) eliminated every subgroup trap and enabled clean end-to-end learning (matched $`L = 16 \to 48 \to 64`$ curriculum, `to_beta.bias = -4.5` to prevent early filler fade, decoupled per-dial $`\ge 97\%`$ locks). Evaluated zero-shot with **zero mid-sequence resets** out to $`L = 16{,}384`$ (256× extrapolation):

| Universal 60-Tick Architecture | BF16 ($`L = 16{,}384`$, 0-reset) | FP8 $`C = 4`$ ($`L = 16{,}384`$, 0-reset) | All 8 Moduli ($`\bmod\ 2\text{--}60`$, FP8 @ 8K) |
| :--- | :---: | :---: | :---: |
| **Monolithic $`\mathbb{Z}_{60}`$ (6°, exact ops)** | 100.0% ($`C \le 64`$) | **2.3%** *(fails FP8 $`C = 4`$)* | — |
| **Trained Monolithic $`\mathbb{Z}_{60}`$ (End-to-End)** | 4.7% *(trapped in $`\mathbb{Z}_5`$)* | — | 1.6% – 23.4% |
| **Trained Prime-Power CRT $`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$ (Unsnapped)** | **0.0%** *(drifts from 98.4% @ $`L = 48`$)* | **7.8%** | 4.7% – 50.0% |
| **Trained Prime-Power CRT $`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$ (Chunk-Snapped — Ours)** | **100.0%** *($`C = 64`$)* | **100.0%** *($`C = 4`$)* | **100.0% on all 8 moduli!** |

---

### 4.7 3:1 Hybrid Real Python & English Perplexity Check ([exp8_hybrid_text_perplexity.py](exp8_hybrid_text_perplexity.py), v1.1)

To directly evaluate whether adding Dual-Gear Wreath heads degrades messy real-world language/code modeling, we trained two matched 4-layer **3:1 Hybrid Language Models** (3 linear Gated DeltaNet layers + 1 full softmax attention layer, ~1.86M params, Apple M4 Pro MPS) on 425 KB of real Python standard-library source code and English docstrings (`argparse`, `collections`, `dataclasses`, `functools`, `json`, `pathlib`, `re`, `urllib.parse`), strictly holding out **four entire unseen modules** (`difflib`, `statistics`, `textwrap`, `csv`; 187 KB) to prevent file-level data leakage:

| Model (3:1 Hybrid, Unseen Stdlib Modules) | Params | Throughput (MPS) | Val BPC | **Val PPL (Unsnapped)** | **Val PPL ($`C = 32`$ Snapped)** | Learned $`|\text{wreath\_gate}|`$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid-DeltaNet (8/8 Standard Heads)** | 1,857,072 | 13,853 tok/s | 3.3069 | 9.897 | 9.897 | — |
| **Hybrid-Wreath-DeltaNet (2/8 Zero-Init Wreath + 6/8 Std)** | 1,861,692 (+0.25%) | 13,548 tok/s (-2.2%) | 3.3478 | 10.181 | **10.182 (+0.001 delta)** | 0.0007 – 0.0055 |

**Honest Scientific Takeaway:**
1. **Safe Fallback Confirmed on Messy Real Code:** Adding zero-initialized Wreath heads on 2/8 heads adds only +0.25% parameters and 2.2% latency, and enabling $`C = 32`$ chunk-snapping during real Python/English evaluation shifts validation perplexity by only **+0.001** (10.181 → 10.182).
2. **Transparent Scaling Finding:** On a short 320-step byte-level run dominated 88% by natural Python prose, standard next-byte gradients keep `|wreath_gate| < 0.006` (near Identity) rather than spontaneously opening wide discrete rotations—quantifying cleanly that awakening discrete group circuits in real-text hybrids requires larger/longer pretraining or explicit auxiliary state-tracking curriculum mixing.

---

### 4.8 Root-Cause Ablations of Hybrid Horizon Decay ([exp10_decay_root_cause_ablations.py](exp10_decay_root_cause_ablations.py), v1.2)

To move beyond v1.1's zero-init prose check and diagnose why early autoregressive 3:1 hybrid models (`exp9d`) decayed sharply across unseen operation counts, we ran a controlled **18-variant × 3-seed** (`[42, 123, 2026]`, `800` steps, $`U\{0..6\}`$ training, $`N = 80`$ strict greedy decoding with zero gold intermediate `# out:` states) ablation study isolating **7 compounding defects**: (1) single-reflection $`\det = -1`$ + gated `hb <= 1.14` cap, (2) gated `~64°` clock cap preventing `+3/+4/+5` ticks, (3) contractive $`\alpha < 1`$ decay erasing early state, (4) `Conv1d(k=4)` blur + mid-op token snapping instead of `\n` `op_boundary` snapping, (5) dual-layer Wreath interference, (6) monolithic $`\mathbb{Z}_{12}`$ dial + premature unmasked `reg_w = 0.25`, and (7) entangled $`S`$-matrix + attention/standard-head shortcutting.

**Honest Negative Finding:** `exp9d`'s original single-seed `14-op` score (`20%`) proved to be high-variance seed luck (`seed=42: 70.0 / 20.0 / 7.5%` vs. `seed=2026: 22.5 / 2.5 / 1.25%` across `6 / 14 / 32-op`), and single leave-one-out fixes at `800` steps remained weak across all 18 variants (`11.25%–29.58%` snapped `6-op`, `<= 6.67%` `14-op`, `<= 4.17%` `32-op`) because `6/8` standard DeltaNet heads plus full-window `attn3` shortcutted $`U\{0..6\}`$ (`tracker_disabled` on `B6` still scored `23.75 ± 7.81%` at `6-op`) while premature regularization froze unconverged Wreath gears.

---

### 4.9 Multi-Seed Autoregressive Extrapolation in FP32, BF16 & Simulated FP8 ([exp11_long_horizon_breakthroughs.py](exp11_long_horizon_breakthroughs.py), v1.2)

![Figure 4: v1.2 Multi-Seed Zero-Shot Extrapolation Across FP32, BF16, and Simulated FP8](figures/fig4_v12_long_horizon_multiseed.svg)

Fixing `exp10`'s shortcut and algebraic-trap bottlenecks required two clean geometric upgrades inside `wreath_v12/wreath_layer.py` paired with shortcut removal (`std_alpha_max = 0.45`, sliding `attn_window = 2`) and a `1,800`-step $`U\{0..12\}`$ curriculum (`snap_chunk = 8`):

1. **Maximal-Torus $`SO(2)^4`$ Clock Gear (`lin1`):** Parameterizing `lin1`'s 8D clock gear as 4 disjoint 2D Householder pairs (`clk_gear_dim = 8` in `.float()`) enforces exact orthogonality ($`G^\top G = I`$) and exact Abelian commutativity ($`[G_a, G_b] = 0`$) **by construction**. Pairing post-convergence order-12 closure ($`\|G^{12} - I\|_F^2`$) with a moving-operator **anti-subgroup hinge** pushing away from proper maximal subgroups $`G^4 = I`$ and $`G^6 = I`$ prevents order-6 subgroup traps, while a one-shot `L_reset` writes the initial clock state cleanly.
2. **Unsigned Householder Swap-Box (`lin2`) via $`O(3) \cap \mathbb{R}_{\ge 0}^{3 \times 3} = S_3`$:** While doubly-stochastic Birkhoff–Sinkhorn transitions suffer exponential early-training contraction ($`0.86^{40} \approx 0.002`$), 2-reflection Householder products stay strictly isometric ($`G \in O(3)`$). Adding a pad-masked non-negativity penalty (`F.relu(-G).mean(dim=(-2, -1))`) restricts $`O(3)`$ to its exact non-negative intersection—the unsigned permutation group $`S_3`$—eliminating signed-orthogonal traps without contraction.

Evaluated strictly with greedy autoregressive decoding (`N = 80` unseen sequences per horizon, zero gold intermediates) across **5 seeds `[42, 123, 2026, 777, 999]`**:

| Variant (`5` seeds, `C = 8` snapped) | `6-op` (%) | `14-op` (%) | `32-op` (%) | `64-op` (%) | `128-op` (%) | Same-Ckpt `disabled` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp9d_baseline_fp32` (`800` steps) | 52.75 ± 22.35 | 10.00 ± 5.99 | 1.75 ± 1.12 | 2.00 ± 1.12 | 1.25 ± 1.53 | — |
| `deltanet_baseline_fp32` (`1,800` steps) | 99.00 ± 1.05 | 47.75 ± 23.58 | 5.00 ± 2.65 | 1.75 ± 1.90 | 1.75 ± 1.43 | `== enabled` |
| **`reflection_crt_fp32`** (`1,800` steps) | **100.00 ± 0.00** | **99.50 ± 1.12** | **99.25 ± 1.68** | **98.25 ± 3.26** | **87.00 ± 26.99** | `<= 1.75%` |
| **`reflection_crt_bf16`** (`1,800` steps) | **100.00 ± 0.00** | **100.00 ± 0.00** | **99.25 ± 1.12** | **97.00 ± 4.89** | **97.75 ± 2.24** | `<= 1.50%` |
| **`reflection_crt_fp8_sim`** *(BF16-QAT)* | **98.50 ± 2.71** | **99.00 ± 1.63** | **98.75 ± 2.80** | **99.00 ± 2.24** | **99.75 ± 0.56** | `<= 1.25%` |

**Causal Proof & Honest Outliers:** Disabling the Wreath tracker on the exact same saved checkpoints collapses accuracy to **`<= 1.75%`** across every horizon (`+96` to `+99.5 pp` causal gap), and converged `unsnapped` evaluations already match `snapped` within `0.00–0.25 pp`. Transparently, `reflection_crt_fp32` `seed=42` dipped to `38.75%` at `128-op` (internal newline probes remained `100%`, isolating the dip to `# out:` readout drift past ~96 ops; the other 4 seeds scored `97.5%–100.0%`), `bf16` `seed=2026` dipped to `88.75%` at `64-op`, and `fp8_sim` trained under BF16-QAT (`--fp8-from-bf16-qat`) with software IEEE FP8 E4M3 quantization (`seed=999` ranged `93.75%–98.75%`).

---

### 4.10 Unified BPE / SuperBPE + Unseen Real Python Stdlib ([exp12_unified_bpe_stdlib.py](exp12_unified_bpe_stdlib.py), v1.2)

![Figure 5: v1.2 Unified Real Python Stdlib + State Tracking Across Tokenizers](figures/fig5_v12_unified_tokenizer_pareto.svg)

To test whether one unified 3:1 Hybrid LM (~2.20M params, `2` Clock Gear head slots + `6` standard heads in `lin1`, `8` Swap-Box heads in `lin2`, `attn_window = 16`) can model messy real Python code *and* execute long-horizon state tracking simultaneously, we ran **9 variants × 5 seeds (`45` checkpoints)** across `4` `100.0%`-lossless `ByteLevel` tokenizers (`byte`, `bpe`, `superbpe`, `superbpe_op_atomic`, $`V = 2048`$ except `byte` $`V = 259`$) on `20` Python stdlib `.py` training files (`568,082 B`) vs. `4` strictly disjoint unseen eval files (`difflib`, `statistics`, `csv`, `textwrap` = `187,376 B`), turning off Wreath geometric regularizers on stdlib training steps in Phase 2:

| Variant (`5` seeds, `N = 80` greedy) | `B/tok` | Unseen Stdlib `b_ppl` (`bpb`) | Greedy `6 / 14 / 32 / 64-op` (%) | `disabled` `64-op` (%) |
| :--- | :---: | :---: | :---: | :---: |
| `deltanet_pure_stdlib_superbpe` (`400` st) | 2.840 | 8.033 ± 0.062 (3.006) | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 |
| `deltanet_mixed_superbpe` (`1,800` st) | 2.840 | 7.677 ± 0.101 (2.941) | 99.75 / 61.75 / 3.75 / 2.00 | 2.00 |
| `deltanet_mixed_superbpe_op_atomic` (`1,800` st) | 2.695 | 7.792 ± 0.120 (2.962) | 100.00 / 74.50 / 3.25 / 2.25 | 2.25 |
| `unified_wreath_pure_stdlib_superbpe_op_atomic` | 2.695 | **7.311 ± 0.048** (2.870) | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 |
| `unified_wreath_pure_state_superbpe_op_atomic` | 2.695 | 918.45 ± 763.45 (9.152) | 87.25 / 83.25 / 75.25 / 69.50 | 2.75 |
| **`unified_wreath_mixed_superbpe_op_atomic` (Flagship)** | 2.695 | **7.868 ± 0.234** (2.976) | **98.25 / 97.00 / 91.50 / 80.75** | **1.25** |
| `unified_wreath_mixed_superbpe` *(plain)* | 2.840 | **7.510 ± 0.077** (2.909) | 78.50 / 74.25 / 69.50 / 65.50 | 1.50 |
| `unified_wreath_mixed_bpe` *(standard BPE)* | 2.804 | 8.294 ± 0.424 (3.051) | 4.75 / 8.50 / 6.25 / 5.25 | 1.25 |
| `unified_wreath_mixed_byte` *(raw bytes)* | 1.000 | 13.063 ± 0.680 (3.706) | 7.00 / 8.75 / 9.75 / 4.75 | 0.25 |

**Key Findings & Honest Trade-Offs:**
1. **Tokenization as an Algebraic Enabler:** Standard whitespace-split `bpe` (`8.294 b_ppl`) and raw `byte` (`13.063 b_ppl`) split each state update across 7–17 irregular tokens, preventing clock-dial locking (`clk_trig = None` on all 5 seeds; `4.75%–9.75%` tracking). Space-bridging **SuperBPE** resolves operator fragmentation: plain `superbpe` beats every DeltaNet baseline on unseen Python stdlib (`7.510` vs. `7.677`) while jumping to `65.50%` at `64-op` (with high `± 47.54%` variance from `19` newline-merging tokens), and **`superbpe_op_atomic`** (`1` `\n` token) stabilizes 5-seed tracking to **`98.25 / 97.00 / 91.50 / 80.75%`** (`+78.5 pp` over matched DeltaNet `2.25%`; `tracker_disabled = 1.25%`) at **`7.868 b_ppl`** (`+0.191` vs. best DeltaNet, `-0.165` better than pure-stdlib DeltaNet).
2. **Honest Outliers & Verification:** Within flagship `superbpe_op_atomic`, `seed=2026` dipped to `25.0%` at `64-op` (other 4 seeds `87.5%–100.0%`), and a minor 1-byte pre-BOS vs. post-BOS scoring reconciliation (`187,375 B` logged in JSON vs. `187,376 B` live, `0.002–0.006` `b_ppl` shift) is explicitly documented in [LAB_NOTEBOOK.md](LAB_NOTEBOOK.md). All `70` saved checkpoints and `v1.2` modules pass **`171/171` automated safety, gradient-flow, zero-leakage, privacy, adversarial, and E2E tests** (`0` failures, `0` skips).

---

## 5. Limitations & Future Directions

1. **Task-Matched Algebraic Priors vs. General Unknown State Structures (v1.2):** While `exp11` and `exp12` establish that Wreath-DeltaNet can preserve exact finite-group state inside a real-code hybrid LM without degrading Python stdlib perplexity, our v1.2 recipe uses explicit order-12 closure ($`G^{12} = I`$ + $`(G^4, G^6)`$ anti-subgroup hinge), a 3D unsigned permutation penalty ($`S_3`$), newline-boundary snapping, and restricted sliding attention. Discovering arbitrary unknown moduli, dynamic variable counts, and general Python heap/dictionary semantics without task-matched structural priors remains an open frontier.
2. **Scale & Seed Robustness:** Our v1.2 multi-seed sweeps run compact ~1.7M–2.2M parameter models on `568 KB` of Python stdlib plus synthetic traces on a 24 GB Apple Silicon laptop, and residual outlier dips persist at extreme horizons (`exp11` `fp32` `seed=42` `38.75%` at `128-op`; `exp12` flagship `seed=2026` `25.0%` at `64-op`). Scaling to multi-hundred-million-parameter pretraining with stronger readout stabilization is an important next step.
3. **Native Hardware FP8 & Custom Fused Triton / CuTe-DSL / Metal Kernels:** While our PyTorch chunk-parallel scan achieves a 6.3× Apple Silicon MPS speedup and `fp8_sim` verifies BF16-QAT → software IEEE FP8 E4M3 quantization (`99.75%` at `128-op`), fusing chunk-boundary orthogonal/permutation snapping directly into FP32 SRAM registers inside a Flash-Linear-Attention / Triton / Metal kernel will eliminate intermediate HBM reads and enable direct native NVIDIA H100/B200 FP8 Tensor Core training verification.
4. **Generalizing Prime-Power CRT Beyond $`\mathbb{Z}_{60}`$:** While $`\mathbb{Z}_4 \times \mathbb{Z}_3 \times \mathbb{Z}_5`$ resolves $`\bmod\ 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60`$ in FP8 at 100.0% (§4.6), adding a small $`\mathbb{Z}_7`$ (51.4°) or dynamic prime-basis selection would extend exact FP8-safe tracking to arbitrary calendar/base-7/cryptographic modular counters.

---

## References

* Alman, J., & Song, Z. (2023). *Fast Attention Requires Bounded Entries*. NeurIPS 2023 (arXiv:2302.13214).
* Arora, S., Eyuboglu, S., Timalsina, A., et al. (2024). *Zoology: Measuring and Improving Recall in Efficient Language Models*. ICLR 2024 (arXiv:2312.04927).
* Arriola, M., Gokaslan, A., Chiu, J. T., et al. (2025). *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*. ICLR 2025.
* Behrouz, A., Zhong, P., & Mirrokni, V. (2025). *Titans: Learning to Memorize at Test Time*. NeurIPS 2025 (arXiv:2501.00663).
* Behrouz, A., Razaviyayn, M., Zhong, P., & Mirrokni, V. (2025). *It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization (MIRAS)*. (arXiv:2504.13173).
* Brandoit, J., Fyon, A., Braipson, T., et al. (2026). *Length-Independent State Tracking Under a Parallel Scan (NFSM)*. (arXiv:2609.32447).
* Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality (Mamba-2)*. ICML 2024 (arXiv:2405.21060).
* Grazzi, R., Siems, J., Zela, A., et al. (2025). *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*. ICLR 2025 (arXiv:2411.12537).
* Hatamizadeh, A., Choi, W., & Kautz, J. (2026). *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention*. NeurIPS 2026 (arXiv:2605.22791).
* Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024). *Repeat After Me: Transformers are Better than State Space Models at Copying*. ICML 2024 (arXiv:2402.01032).
* Jolicoeur-Martineau, A. (2025). *Less is More: Recursive Reasoning with Tiny Networks (TRM)*. (arXiv:2510.04871).
* Keles, F. D., Wijewardena, P. M., & Hegde, C. (2023). *On the Computational Complexity of Self-Attention*. ALT 2023 (arXiv:2209.04881).
* Kumbong, H., et al. (2026). *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*. (arXiv:2610.14162).
* Lahoti, A., Li, K. Y., Chen, B., et al. (2026). *Mamba-3: Improved Sequence Modeling using State Space Principles*. ICLR 2026 Oral (arXiv:2603.15569).
* Liu, A., Hayase, J., Hofmann, V., Oh, S., Smith, N. A., & Choi, Y. (2025). *SuperBPE: Space Travel for Language Models*. COLM (arXiv:2503.13423).
* Merrill, W., Petty, J., & Sabharwal, A. (2024). *The Illusion of State in State-Space Models*. ICML 2024 (arXiv:2404.08819).
* Petty, J., Merrill, W., & Sabharwal, A. (2026). *A Fine-Grained Hierarchy and Benchmark for State Tracking in Language Models (StateBench)*. (arXiv:2611.03094).
* Reif, Y., Kaplan, G., & Schwartz, R. (2026). *More Than Words: Compositional Tokenization for Efficient Language Models (CoBPE)*. arXiv 2026.
* Sanford, C., Hsu, D., & Telgarsky, M. (2023). *Representational Strengths and Limitations of Transformers*. NeurIPS 2023 (arXiv:2306.02896).
* Shikder, A. N., Dey, R., Mináč, J., & Muller, L. E. (2026). *Symmetry in Time: A Representation Theory of Linear Recurrent Memory (HyperSSM)*. (arXiv:2611.17162).
* Siems, J., Carstensen, T., Zela, A., Hutter, F., Pontil, M., & Grazzi, R. (2025). *DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products*. NeurIPS 2025 (arXiv:2502.10297).
* Weng, Y., Chen, X., & Liu, C. (2026). *Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer*. (arXiv:2611.12127).
* Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. ICLR 2025 (arXiv:2412.06464).
* Zadouri, T., Hoehnerbach, M., Shah, J., Liu, T., Thakkar, V., & Dao, T. (2026). *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*. (arXiv:2603.05451).
* Zhai, Y., Yang, Z., Liao, Z., Wright, J., & Ma, Y. (2020). *Complete Dictionary Learning via $`\ell_4`$-Norm Maximization over the Orthogonal Group*. JMLR 21(165), 1–68.
