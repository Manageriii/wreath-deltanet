# Unified BPE/SuperBPE & Real Python Stdlib (`exp12`)

In [02_long_horizon_breakthroughs_exp11.md](02_long_horizon_breakthroughs_exp11.md), our model only spoke a tiny `23`-token synthetic language (`VOCAB_SIZE=23`). Real software tasks require a **unified language model** that can read and write real Python standard-library code *and* keep exact long-horizon state without forgetting!

[../exp12_unified_bpe_stdlib.py](../exp12_unified_bpe_stdlib.py) tests whether a single model can do **both** at once—and reveals why tokenization design makes or breaks the tracker.

---

## 1. The Split: `TRAIN_MODULES` vs Strictly Unseen `VAL_MODULES`

In [../wreath_v12/stdlib_corpus.py](../wreath_v12/stdlib_corpus.py), `load_stdlib_split("full_tree")` loads real `.py` source files from Python's own standard library:

- **`TRAIN_MODULES` (20 `.py` files, `568,082` UTF-8 bytes):** `argparse`, `collections`, `dataclasses`, `functools`, `json` (`6` files), `pathlib` (`4` files), `re` (`5` files), and `urllib.parse`.
- **`VAL_MODULES` (4 strictly unseen `.py` files, `187,376` UTF-8 bytes):** `difflib` (`85,247 B`), `statistics` (`62,238 B`), `csv` (`20,509 B`), and `textwrap` (`19,382 B`).

Zero files overlap between train and validation (`verify_zero_leakage` enforces this automatically).

---

## 2. How to Compare Perplexity Fairly Across Tokenizers

Suppose Tokenizer A chops `"def mean(data):"` into `15` single-byte tokens, while Tokenizer B packs it into `5` subword tokens. Comparing raw **token perplexity** (`token_ppl`) directly is unfair because a model predicting `1` byte at a time has an easier per-step choice than one predicting a whole word!

So [../wreath_v12/eval_utils.py](../wreath_v12/eval_utils.py) computes **byte-normalized perplexity** (`byte_normalized_ppl`) alongside `token_ppl` and `bytes_per_token`:

$$
\text{bpb} = \frac{\text{total\_nats}}{\text{total\_bytes} \cdot \ln(2)}, \qquad \text{byte\_normalized\_ppl} = \exp\!\left(\frac{\text{total\_nats}}{\text{total\_bytes}}\right) = 2^{\text{bpb}}
$$

No matter how a tokenizer chunks the text, `total_nats / total_bytes` measures uncertainty **per UTF-8 byte** of the exact same `187,376 B` validation files!

> **Note on `187,375` vs `187,376` bytes:** `results/exp12_unified_bpe_stdlib.json` recorded `stdlib_ppl.total_bytes = 187,375.0` (1 byte shy of `val_bytes = 187,376`) because `eval_text_ppl` originally skipped scoring `ids[0]` before a `<BOS>`-prepend fix in `eval_utils.py`. Live post-BOS scoring evaluates all `187,376` UTF-8 bytes (shifting `byte_normalized_ppl` by only `0.002–0.006` and state tracking by `0.00 pp`).

---

## 3. Four Tokenizers in `UnifiedTokenizer` (`V=2048` vs `byte` `V=259`)

All 4 modes in [../wreath_v12/tokenizer.py](../wreath_v12/tokenizer.py) use `ByteLevel` (`100.0%` lossless encode/decode round-trip across all train, unseen val, and state strings):

1. **`byte` (`vocab_size=259`):** `1.0000 B/tok`, `1` `\n` token, `64-op` prompt = `897.81` tokens.
   - **Why it fails:** Every operation like `a, b = b, a\n` (`12` byte tokens) or `t = (t + 5) % 12\n` (`17` byte tokens) takes `12–17` tokens, breaking the clock-dial trigger (`clk_trig = None` on all 5 seeds -> `7.00%` at `6-op`!), and `train_seq_len=128` fits only ~3 lines of Python (`byte_normalized_ppl = 13.063 ± 0.680`).
2. **`bpe` (`vocab_size=2048`):** Standard byte-pair encoding (`2.8037 B/tok`, `1` `\n` token).
   - **Why it fails:** Merges inside words, splitting `a, b = b, a` (`7` BPE tokens, `8` with `\n`) and `t = (t + 5) % 12` (`9` BPE tokens, `10` with `\n`) across `7–10` irregular tokens (`571.5` tokens at `64-op`), again breaking clock convergence (`4.75%` at `6-op`).
3. **`superbpe` (`vocab_size=2048`):** Cross-word SuperBPE (`2.8398 B/tok`) merges across spaces.
   - **Why it explodes in variance:** It gets the lowest stdlib PPL (`7.510 ± 0.077`), **but** merges digits/commas and newlines into **`19` different `\n`-containing tokens**! Different seeds break at boundaries differently (`65.50 ± 47.54%` at `64-op`; e.g., `seed=123` drops from `85.0%` unsnapped to `21.25%` snapped).
4. **`superbpe_op_atomic` (`vocab_size=2048`):** Uses `ATOMIC_RE` (`10` multi-char ops + `12` single chars) to lock state-tracking tokens **first**, then runs 2-stage SuperBPE on stdlib! Result: **`1` newline token**, crisp `22 / 38 / 74 / 138` tokens for `6/14/32/64-op`, and **`2.6952 B/tok`** on stdlib!

```python
from wreath_v12.tokenizer import ATOMIC_RE

sample_op = "a, b, c, t = 1, 2, 3, 11\na, b = b, a\nt = (t + 5) % 12\n# out: "
print("Atomic tokens:", ATOMIC_RE.findall(sample_op))
# ['a, b, c, t = ', '1', ', ', '2', ', ', '3', ', ', '11', '\n', 'a, b = b, a', '\n', 't = (t + 5) % 12', '\n', '# out: ']
```

---

## 4. Architecture & 2-Phase Mixing Schedule

In `exp12`, the flagship `unified_wreath_mixed_superbpe_op_atomic` (`2,200,393` params) adapts `Hybrid3to1WreathLM` for mixed code + state:
- `lin0`: `8` standard DeltaNet heads (`std_alpha_max=0.50`).
- `lin1`: **`2` head slots reserved for the decoupled `SO(2)^4` Clock Gear + `6` standard DeltaNet heads** (`layer_wreath_heads=(None, 2, 8)`, `layer_swap_heads=(None, 0, 8)`).
- `lin2`: `8` dedicated `3D` Swap-Box ($`S_3`$) heads (`layer_swap_heads=(None, 0, 8)`).
- `attn3`: `rope_sliding` (`attn_window=16`).
- **2-Phase Training:** Phase 1 trains state tracking (`max_ops <= 12`). Once the clock & swap triggers fire (or after `phase1_frac`), Phase 2 mixes real stdlib batches (`train_seq_len=128`) every `2` steps—crucially turning **off** Wreath geometric regularizers on stdlib passes!

---

## 5. Full 5-Seed `exp12` Results & Honest Trade-Offs

All 9 variants ran over **5 seeds `[42, 123, 2026, 777, 999]`** (`N=80` greedy eval; `results/exp12_unified_bpe_stdlib.json`):

| Variant (`steps`) | `B/tok` | `byte_norm_ppl` (`mean±std`) | `bpb` | `tok_ppl` | Greedy `6 / 14 / 32 / 64-op` (%) | `disabled` `64-op` (%) |
|---|---:|---:|---:|---:|---|---:|
| `deltanet_pure_stdlib_superbpe` (400) | `2.840` | `8.033 ± 0.062` | `3.006` | `371.28` | `0.00 / 0.00 / 0.00 / 0.00` | `0.00` |
| `deltanet_mixed_superbpe` (1800) | `2.840` | `7.677 ± 0.101` | `2.941` | `326.58` | `99.75 / 61.75 / 3.75 / 2.00` | `2.00` |
| `deltanet_mixed_superbpe_op_atomic` (1800) | `2.695` | `7.792 ± 0.120` | `2.962` | `253.16` | `100.00 / 74.50 / 3.25 / 2.25` | `2.25` |
| `unified_wreath_pure_stdlib_superbpe_op_atomic` (400) | `2.695` | `7.311 ± 0.048` | `2.870` | `213.13` | `0.00 / 0.00 / 0.00 / 0.00` | `0.00` |
| `unified_wreath_pure_state_superbpe_op_atomic` (1800) | `2.695` | `918.450 ± 763.453` | `9.152` | `2.23e8` | `87.25 / 83.25 / 75.25 / 69.50` | `2.75` |
| **`unified_wreath_mixed_superbpe_op_atomic` (Flagship)** | `2.695` | **`7.868 ± 0.234`** | **`2.976`** | `260.17` | **`98.25 / 97.00 / 91.50 / 80.75`** | **`1.25`** |
| `unified_wreath_mixed_superbpe` (1800) | `2.840` | `7.510 ± 0.077` | `2.909` | `306.74` | `78.50 / 74.25 / 69.50 / 65.50` | `1.50` |
| `unified_wreath_mixed_byte` (1800) | `1.000` | `13.063 ± 0.680` | `3.706` | `13.06` | `7.00 / 8.75 / 9.75 / 4.75` | `0.25` |
| `unified_wreath_mixed_bpe` (1800) | `2.804` | `8.294 ± 0.424` | `3.051` | `378.71` | `4.75 / 8.50 / 6.25 / 5.25` | `1.25` |

### Honest Capability-vs-Perplexity Trade-Offs
- **Unified Flagship Wins Both:** `unified_wreath_mixed_superbpe_op_atomic` achieves **`7.868 ± 0.234`** unseen `byte_normalized_ppl` (per-file: `csv 5.807`, `textwrap 5.889`, `difflib 7.382`, `statistics 10.403`)—just `+0.191` behind `deltanet_mixed_superbpe` (`7.677`) and `+0.076` behind `deltanet_mixed_superbpe_op_atomic` (`7.792`), while beating DeltaNet by **`+78.5 pp`** at `64-op` (`80.75%` vs `2.25%`) and collapsing to `<= 1.25%` when `tracker_disabled`.
- **Honest `seed=2026` Outlier:** Across the 5 flagship seeds, `seed=123` and `seed=777` hit `100.0%` at `64-op`, `seed=999` hit `91.25%`, `seed=42` hit `87.5%`, **and `seed=2026` dipped to `25.0%` at `64-op`** (causing the `80.75 ± 31.64%` spread; clock accuracy remained `99.50%` mean while `swaps_abc` averaged `81.25%`).
- **Specialists vs Generalist:** Training on `pure_stdlib` lowers `byte_normalized_ppl` to `7.311` (`0.00%` tracking), while `pure_state` collapses on Python stdlib (`918.45` PPL). Mixing both with `superbpe_op_atomic` is what preserves both worlds.

Next, how do we prove none of these results rely on cheating, leakage, or broken checkpoints? See [04_checkpoints_and_safety_tests.md](04_checkpoints_and_safety_tests.md).
