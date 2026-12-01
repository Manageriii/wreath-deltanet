# Start Here: From 5-Line PyTorch to `wreath-deltanet` v1.2

Welcome! If you already know how `[B, L, d]` tensors work, what `nn.Linear` does, how to write a `for` loop, how `%` modulo wraps numbers, what `sigmoid` and `.clamp()` output, and how the standard 5-line PyTorch training loop runs, you already know **every single building block** behind `wreath-deltanet` v1.2.

These 6 guides walk you step-by-step from those exact primitives to:
1. Why linear attention trackers forget over long sequences (`exp10`).
2. How Householder mirrors, Prime-Power Chinese Remainder Theorem (CRT) clocks, chunk snapping, and FP8 E4M3 quantization solve long-horizon extrapolation out to `64-op` and `128-op` (`exp11`).
3. How Operator-Atomic SuperBPE merges state-tracking ops with real Python standard library code (`exp12`).
4. How checkpoints, greedy evaluation, gradient-flow checks, and zero-leakage tests keep every claim honest.
5. Where every module in `wreath_v12/` lives and how to test your understanding with hands-on exercises.

---

## Study Roadmap

| Guide | What You Will Learn | Link |
|---|---|---|
| **01** | Why `exp9d` collapsed (`80.0% -> 22.5% -> 5.0%`), the 7 defects, and `exp10`'s 18-variant ablation | [01_why_trackers_forget_exp10.md](01_why_trackers_forget_exp10.md) |
| **02** | Householder mirrors (`H = I - hb * k @ k^T`), `lin2` Swap-Box, `lin1` `SO(2)^4` Clock Gear, CRT `Z_4 x Z_3`, snapping, BF16 vs FP8 E4M3 (`exp11`) | [02_long_horizon_breakthroughs_exp11.md](02_long_horizon_breakthroughs_exp11.md) |
| **03** | Byte vs BPE vs SuperBPE vs `superbpe_op_atomic`, unseen Python stdlib PPL (`187,376 B`), and trade-offs (`exp12`) | [03_unified_bpe_stdlib_exp12.md](03_unified_bpe_stdlib_exp12.md) |
| **04** | `.pt` + `.json` checkpoints, greedy eval (zero gold `# out:`), same-checkpoint ablations, gradient flow, zero-leakage, privacy | [04_checkpoints_and_safety_tests.md](04_checkpoints_and_safety_tests.md) |
| **05** | Full `wreath_v12/` module tour (`[B, L, d]` shapes, key classes) + 6 self-check exercises with answers | [05_code_walkthrough.md](05_code_walkthrough.md) |
| **Log** | Full honest multi-seed research log (`v1.0`, `v1.1`, and `v1.2`) | [../LAB_NOTEBOOK.md](../LAB_NOTEBOOK.md) |

---

## Glossary Bridge: Your PyTorch Toolkit -> `wreath_v12`

| What You Already Know | How `wreath_v12` Uses It | Where to See It |
|---|---|---|
| `[B, L, d]` tensor | `B` = batch size, `L` (called `T` in `wreath_v12`) = sequence length, `d = 192` features (`8` heads x `24` dims/head) | [../wreath_v12/model.py](../wreath_v12/model.py) (`Hybrid3to1WreathLM`) |
| `nn.Linear(in_f, out_f)` | Turns each token's `192`-dim vector into keys, values, mirror normals (`w_hh_k`, `c_hh_k`), or gates | [../wreath_v12/wreath_layer.py](../wreath_v12/wreath_layer.py) (`WreathLinearLayer`) |
| `for t in range(T):` | Steps through tokens one by one, updating an `O(1)` memory matrix `S` (`S = alpha * S + ...`) | `sequential_delta_scan`, `sequential_group_scan` |
| `%` modulo (`(t + dt) % 12`) | Rotating a 2D clock hand by `30° * dt` wraps around `360° = 0°` automatically—geometric modulo! | `rot2d`, `WreathLinearLayer._forward_householder_clk_gear` |
| `torch.sigmoid(u)` | Smoothly squashes raw logits into `(0, 1)`, e.g. write gate `beta` or reflection strength `hb = 2 * sigmoid(...)` | `apply_deadzone_gate`, `apply_alpha_gate` |
| `.clamp(0.0, 1.0)` | Creates flat dead-zone shelves at exact `0.0` and exact `1.0` so gates stop leaking, and caps FP8 at `448.0` | `apply_deadzone_gate`, `quantize_fp8_e4m3` |
| 5-line training loop | `optimizer.zero_grad()` -> `out = model(x)` -> `loss` -> `loss.backward()` -> `optimizer.step()` | [../exp11_long_horizon_breakthroughs.py](../exp11_long_horizon_breakthroughs.py) |

---

## Toy Example: A Tiny State Tracker Using Only Your 7 Primitives

Before touching the full `3:1` Hybrid model, look at how a tiny PyTorch model uses `[B, L, d]`, `nn.Linear`, `for`, `%`, `sigmoid`, `.clamp()`, and the 5-line training loop to track a `mod 12` clock:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class ToyModuloTracker(nn.Module):
    def __init__(self, vocab_size: int = 16, d_model: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)       # [B, L] -> [B, L, d]
        self.to_gate = nn.Linear(d_model, 1)               # raw write gate
        self.to_step = nn.Linear(d_model, 1)               # raw clock delta
        self.head = nn.Linear(1, 12)                       # predict mod-12 class

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)                            # [B, L, d]
        B, L, _ = x.shape

        # Dead-zone gate: sigmoid squashes to (0, 1), clamp makes exact 0 and 1 shelves
        raw_beta = torch.sigmoid(self.to_gate(x))          # [B, L, 1]
        beta = torch.clamp((raw_beta - 0.05) / 0.90, 0.0, 1.0)
        delta = self.to_step(x) * 12.0                     # [B, L, 1]

        state = torch.zeros(B, 1, device=x.device)         # O(1) memory per sequence
        for t in range(L):
            # Only write when beta[:, t] > 0; wrap mod 12 with %
            state = (state + beta[:, t] * delta[:, t]) % 12.0
        return self.head(state)                            # [B, 12]


model = ToyModuloTracker()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

# Synthetic batch: B=4 sequences of length L=6
x_ids = torch.randint(0, 16, (4, 6))
target = (x_ids.sum(dim=1) % 12).long()

# The classic 5-line PyTorch training loop:
optimizer.zero_grad()
logits = model(x_ids)
loss = F.cross_entropy(logits, target)
loss.backward()
optimizer.step()
print("loss:", float(loss.item()))
```

Notice the catch in that toy model: if you wrap a **scalar** with `% 12.0`, the jump from `11.9` to `0.0` has a sharp cliff where gradients break! In Guide 02, you will see how `wreath_v12` replaces scalar `% 12` with **2D circular rotations** (`rot2d`), which wrap smoothly with zero cliffs.

---

## Architecture Overview: The `3:1` Hybrid LM

In `wreath_v12/model.py`, `Hybrid3to1WreathLM` stacks **4 layers** (`d_model=192`, `n_heads=8`, `d_head=24`, so `[B, L, 192]` reshapes into `[B, L, 8, 24]`):

```text
input_ids [B, L]
   │
   ▼  nn.Embedding(vocab_size, 192)
x [B, L, 192]
   ├─► lin0: WreathLinearLayer (layer_idx=0) — 8 fast Standard DeltaNet heads
   ├─► lin1: WreathLinearLayer (layer_idx=1) — Clock Gear (SO(2)^4 in exp11; 2 Clock-Gear head slots + 6 Std heads in exp12)
   ├─► lin2: WreathLinearLayer (layer_idx=2) — 8 Swap-Box heads (3D mirrors -> S_3 permutations)
   └─► attn3: HybridFullAttentionLayer      — Sliding-window softmax attention + SwiGLU MLP
   │
   ▼  norm_f (RMSNorm) + head (weight-tied to emb.weight!)
logits [B, L, vocab_size]
```

Why `3:1`? Three `O(L)` linear layers maintain fixed-size memory matrices `S` that do not grow with sequence length `L`, while one bounded attention layer (`attn3` with `attn_window=2` in `exp11` or `16` in `exp12`) handles local token syntax without being able to cheat on long-horizon memory.

---

## Quick Local Verification

You can run the safety and privacy tests locally from the repository root anytime:

```bash
python3 -m pytest tests/ --ignore=tests/e2e -v
```

Ready to see why linear trackers forget in the first place? Head to [01_why_trackers_forget_exp10.md](01_why_trackers_forget_exp10.md).
