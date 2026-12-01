"""
Experiment #9D (v1.2): Variable-Length (n_ops in 0..6) NoPE+RoPE 3:1 Hybrid
===========================================================================
Directly implements Markus's three surgical fixes to Exp 9C's two smoking guns:
  1. Remove learned absolute `pos_emb` -> pure position-free recurrence on linear
     layers (`lin0..lin2`) + relative RoPE on top `attn3` (kills pos-21 shortcut!).
  2. Variable training length `n_ops ~ Uniform{0..6}` on fresh online training
     snippets (impossible to memorize 350 fixed strings; NEVER sees 7..32 ops
     during training so Unseen 14-op [2.3x] & Unseen 32-op [5.3x] are 100% genuine
     zero-shot length extrapolation!).
  3. Active Wreath gate initialization (`swap_sigmoid=0.50`, `clk_tanh=0.54`) so
     the 2 dedicated Wreath heads participate from step 1 rather than staying
     throttled at 2.9% while standard heads absorb early gradients — verified via
     same-checkpoint `tracker_enabled` vs. `tracker_disabled` ablation!

Matched 3-run head-to-head (identical seed=42, batch stream, AdamW + cosine LR, 800 steps):
  - `DeltaNet (8/8 Std)   | +Intermediate State`
  - `Wreath   (2/8 Active)| Final-Only`
  - `Wreath   (2/8 Active)| +Intermediate State`

Reproduce with one command:
    python3 exp9d_varlen_nope_wreath.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp8_hybrid_text_perplexity import SwiGLU
from exp9_intermediate_state_feedback import CumulativeWreathLinearLayer
from exp9c_tokenized_diagnostic import (
    NL_ID,
    OUT_ID,
    PAD_ID,
    VOCAB_SIZE,
    build_tokenized_snippets,
    detokenize_ids,
    greedy_generate_batched,
    score_answers,
    tokenize_str,
)


# =====================================================================
# 1. Relative RoPE Full-Attention Layer (Zero Absolute Position Shortcut)
# =====================================================================
def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """Standard Rotary Position Embedding on [B, H, T, d_head] (out-of-place, MPS-safe)."""
    B, H, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq).view(1, 1, T, half)
    c, s = torch.cos(angles).to(x.dtype), torch.sin(angles).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).reshape_as(x)


class RoPEFullAttentionLayer(nn.Module):
    def __init__(self, d_model: int = 192, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        k = apply_rope(k.view(B, T, self.n_heads, self.d_head).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class Hybrid3to1NoPE(nn.Module):
    """3:1 Hybrid LM with ZERO absolute pos_emb (NoPE linear layers + RoPE top attention)
    and optional active-init Dual-Gear Wreath heads on lin1 & lin2."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 192,
        n_heads: int = 8,
        n_wreath_heads: int = 0,
        active_gate_init: bool = True,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.lin0 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=0)
        self.lin1 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=n_wreath_heads)
        self.lin2 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=n_wreath_heads)
        if n_wreath_heads > 0 and active_gate_init:
            for layer in (self.lin1, self.lin2):
                nn.init.constant_(layer.wreath_swap_gate, 0.0)   # sigmoid(0.0) = 0.50 (awake!)
                nn.init.constant_(layer.wreath_clk_gate, 0.6)    # tanh(0.6)    = 0.537 (awake!)
                nn.init.constant_(layer.w_hh_b.bias, 0.0)        # sigmoid(0.0) = 0.50
        self.attn3 = RoPEFullAttentionLayer(d_model, n_heads)
        self.norm_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight

        self.probe_a = nn.Linear(d_model, 10)
        self.probe_b = nn.Linear(d_model, 10)
        self.probe_c = nn.Linear(d_model, 10)
        self.probe_t = nn.Linear(d_model, 12)

    def forward(
        self,
        ids: torch.Tensor,
        snap_c: int | None = None,
        return_hidden: bool = False,
        disable_tracker: bool = False,
    ):
        x = self.emb(ids)
        x, r0 = self.lin0(x, snap_c=snap_c, disable_tracker=disable_tracker)
        x, r1 = self.lin1(x, snap_c=snap_c, disable_tracker=disable_tracker)
        x, r2 = self.lin2(x, snap_c=snap_c, disable_tracker=disable_tracker)
        x = self.attn3(x)
        h = self.norm_f(x)
        logits = self.head(h)
        if return_hidden:
            return logits, r0 + r1 + r2, h
        return logits, r0 + r1 + r2

    def state_probe_loss(
        self, h: torch.Tensor, positions: list[int], states: list[tuple[int, int, int, int]]
    ) -> torch.Tensor:
        pos_t = torch.tensor(positions, dtype=torch.long, device=h.device)
        hs = h[pos_t]
        ta = torch.tensor([s[0] for s in states], dtype=torch.long, device=h.device)
        tb = torch.tensor([s[1] for s in states], dtype=torch.long, device=h.device)
        tc = torch.tensor([s[2] for s in states], dtype=torch.long, device=h.device)
        tt = torch.tensor([s[3] for s in states], dtype=torch.long, device=h.device)
        return (
            F.cross_entropy(self.probe_a(hs), ta)
            + F.cross_entropy(self.probe_b(hs), tb)
            + F.cross_entropy(self.probe_c(hs), tc)
            + F.cross_entropy(self.probe_t(hs), tt)
        ) / 4.0


# =====================================================================
# 2. Fresh Variable-Length Online Training Batch (n_ops in 0..6 ONLY!)
# =====================================================================
def sample_varlen_online_batch(batch_size: int, max_ops: int, device: str, py_rng: random.Random):
    """Generates fresh variable-length snippets (n_ops ~ Uniform{0..max_ops}) on the fly."""
    items = []
    for _ in range(batch_size):
        n_ops = py_rng.randint(0, max_ops)
        a, b, c = py_rng.randint(0, 9), py_rng.randint(0, 9), py_rng.randint(0, 9)
        clk = py_rng.randint(0, 11)
        lines = [f"a, b, c, t = {a}, {b}, {c}, {clk}"]
        states = [(a, b, c, clk)]
        for _ in range(n_ops):
            r = py_rng.random()
            if r < 0.35:
                lines.append("a, b = b, a")
                a, b = b, a
            elif r < 0.70:
                lines.append("b, c = c, b")
                b, c = c, b
            else:
                dt = py_rng.choice([1, 2, 5])
                lines.append(f"t = (t + {dt}) % 12")
                clk = (clk + dt) % 12
            states.append((a, b, c, clk))

        prompt = "\n".join(lines) + "\n# out: "
        answer = f"{a},{b},{c},{clk}\n"
        p_ids = tokenize_str(prompt)
        a_ids = tokenize_str(answer)
        nl_pos = [idx for idx, tid in enumerate(p_ids) if tid == NL_ID]
        items.append(
            {
                "prompt_ids": p_ids,
                "full_ids": p_ids + a_ids,
                "trace_pos": nl_pos,
                "trace_states": states,
            }
        )

    seq_len = max(len(it["full_ids"]) - 1 for it in items)
    xb = torch.full((batch_size, seq_len), PAD_ID, dtype=torch.long)
    yb = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    ans_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    for b, it in enumerate(items):
        f = it["full_ids"]
        L_in = len(f) - 1
        xb[b, :L_in] = torch.tensor(f[:-1], dtype=torch.long)
        yb[b, :L_in] = torch.tensor(f[1:], dtype=torch.long)
        p_len = len(it["prompt_ids"])
        ans_mask[b, p_len - 1 : L_in] = True
    return xb.to(device), yb.to(device), ans_mask.to(device), items


def eval_split_compact(
    model: Hybrid3to1NoPE,
    items: list[dict],
    device: str,
    check_ops: list[int],
    snap_c: int | None = None,
    disable_tracker: bool = False,
    eval_probe: bool = False,
) -> dict:
    """Evaluates whole-answer greedy generation (final + selected op positions) without
    ever feeding gold intermediate states into evaluation input."""
    n_ops = len(items[0]["trace_pos"]) - 1
    final_preds = greedy_generate_batched(
        model, [it["prompt_ids"] for it in items], device=device, snap_c=snap_c, disable_tracker=disable_tracker
    )
    final_scores = score_answers(final_preds, [it["final_state"] for it in items])

    greedy_by_op = {}
    for k in check_ops:
        if k == n_ops:
            greedy_by_op[f"op_{k}"] = final_scores["whole_exact_pct"]
            continue
        trunc = [it["prompt_ids"][: it["trace_pos"][k] + 1] + [OUT_ID] for it in items]
        preds_k = greedy_generate_batched(
            model, trunc, device=device, snap_c=snap_c, disable_tracker=disable_tracker
        )
        greedy_by_op[f"op_{k}"] = score_answers(preds_k, [it["trace_states"][k] for it in items])["whole_exact_pct"]

    out = {
        "final_greedy_generated": final_scores,
        "greedy_whole_exact_by_op_pct": greedy_by_op,
    }

    if eval_probe:
        model.eval()
        B = len(items)
        max_p = max(len(it["prompt_ids"]) for it in items)
        buf = torch.full((B, max_p), PAD_ID, dtype=torch.long, device=device)
        for b, it in enumerate(items):
            buf[b, : len(it["prompt_ids"])] = torch.tensor(it["prompt_ids"], dtype=torch.long, device=device)
        with torch.no_grad():
            _, _, h = model(buf, snap_c=snap_c, return_hidden=True, disable_tracker=disable_tracker)
            pa = model.probe_a(h).argmax(dim=-1)
            pb_t = model.probe_b(h).argmax(dim=-1)
            pc = model.probe_c(h).argmax(dim=-1)
            pt = model.probe_t(h).argmax(dim=-1)
        probe_by_op = {}
        for k in check_ops:
            ok_k = 0
            for b, it in enumerate(items):
                pos = it["trace_pos"][k]
                if (
                    int(pa[b, pos].item()),
                    int(pb_t[b, pos].item()),
                    int(pc[b, pos].item()),
                    int(pt[b, pos].item()),
                ) == it["trace_states"][k]:
                    ok_k += 1
            probe_by_op[f"op_{k}"] = round(100.0 * ok_k / max(1, B), 1)
        out["causal_probe_whole_exact_by_op_pct"] = probe_by_op
    return out


def get_gates(model: Hybrid3to1NoPE) -> dict:
    if model.lin1.n_wreath_heads == 0:
        return {}
    return {
        "lin1_swap_sigmoid": [round(float(torch.sigmoid(v)), 4) for v in model.lin1.wreath_swap_gate.detach().cpu()],
        "lin1_clk_tanh": [round(float(torch.tanh(v)), 4) for v in model.lin1.wreath_clk_gate.detach().cpu()],
        "lin2_swap_sigmoid": [round(float(torch.sigmoid(v)), 4) for v in model.lin2.wreath_swap_gate.detach().cpu()],
        "lin2_clk_tanh": [round(float(torch.tanh(v)), 4) for v in model.lin2.wreath_clk_gate.detach().cpu()],
    }


def run_exp9d(steps: int = 800):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("=" * 98)
    print(f"EXPERIMENT #9D (v1.2): Variable-Length (n_ops 0..6) NoPE+RoPE Hybrid (device={device}, steps={steps})")
    print("=" * 98)

    # Strictly unseen evaluation splits (same seeds as Exp 8/9 + 32-op 5.3x extrapolation!)
    eval_u6 = build_tokenized_snippets(40, n_ops=6, seed=999)
    eval_u14 = build_tokenized_snippets(40, n_ops=14, seed=2027)
    eval_u32 = build_tokenized_snippets(40, n_ops=32, seed=3030)

    results = {
        "device": device,
        "steps": steps,
        "train_n_ops_range": [0, 6],
        "position_encoding": "NoPE_linear + RoPE_attn3",
        "runs": {},
    }

    configs = [
        ("DeltaNet (8/8 Std)    | +Intermediate", 0, True),
        ("Wreath   (2/8 Active) | Final-Only", 2, False),
        ("Wreath   (2/8 Active) | +Intermediate", 2, True),
    ]

    for run_name, n_w, use_inter in configs:
        torch.manual_seed(42)
        py_rng = random.Random(101)
        model = Hybrid3to1NoPE(
            vocab_size=VOCAB_SIZE, d_model=192, n_heads=8, n_wreath_heads=n_w, active_gate_init=True
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)

        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            xb, yb, ans_mask, items = sample_varlen_online_batch(32, max_ops=6, device=device, py_rng=py_rng)
            logits, reg, h = model(xb, snap_c=None, return_hidden=True)

            ce_snip = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
            ce_ans = F.cross_entropy(logits[ans_mask], yb[ans_mask])
            if use_inter:
                loss_inter = torch.stack(
                    [model.state_probe_loss(h[b], it["trace_pos"], it["trace_states"]) for b, it in enumerate(items)]
                ).mean()
            else:
                loss_inter = ce_snip.new_zeros(())

            reg_w = 0.01 * max(0.0, (step - steps * 0.6) / max(1.0, steps * 0.4)) if n_w > 0 else 0.0
            loss = 0.5 * ce_snip + 2.0 * ce_ans + (1.5 * loss_inter if use_inter else 0.0) + reg_w * reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if step in (200, 400, 600, steps):
                print(
                    f"  [{run_name:<37s}] step {step:3d}/{steps} | "
                    f"ans_ce={ce_ans.item():.4f} | inter_st={loss_inter.item():.4f} | lr={sched.get_last_lr()[0]:.4f}"
                )

        if device == "mps":
            torch.mps.synchronize()
        elapsed = round(time.perf_counter() - t0, 1)
        gates = get_gates(model)

        modes = [("tracker_enabled_unsnapped", None, False)]
        if n_w > 0:
            modes.append(("tracker_enabled_snapped_C8", 8, False))
            modes.append(("tracker_disabled", None, True))

        evals = {}
        for mode_name, sc, dis in modes:
            evals[mode_name] = {
                "unseen_6op_40": eval_split_compact(
                    model, eval_u6, device, [0, 2, 4, 6], snap_c=sc, disable_tracker=dis, eval_probe=use_inter
                ),
                "unseen_14op_40": eval_split_compact(
                    model, eval_u14, device, [0, 4, 8, 12, 14], snap_c=sc, disable_tracker=dis, eval_probe=use_inter
                ),
                "unseen_32op_40": eval_split_compact(
                    model, eval_u32, device, [0, 8, 16, 24, 32], snap_c=sc, disable_tracker=dis, eval_probe=use_inter
                ),
            }

        results["runs"][run_name] = {
            "n_wreath_heads": n_w,
            "intermediate_supervision": use_inter,
            "train_sec": elapsed,
            "learned_gates": gates,
            "evaluations": evals,
        }

        print(f"\n  === {run_name} ({elapsed}s) | Gates: {gates} ===")
        for mode_name, _, _ in modes:
            ev = evals[mode_name]
            u6 = ev["unseen_6op_40"]["final_greedy_generated"]
            u14 = ev["unseen_14op_40"]["final_greedy_generated"]
            u32 = ev["unseen_32op_40"]["final_greedy_generated"]
            print(
                f"    [{mode_name:<26s}] "
                f"U6={u6['whole_exact_pct']:5.1f}% (sw={u6['swaps_abc_pct']}%, clk={u6['clock_t_pct']}%) | "
                f"U14={u14['whole_exact_pct']:5.1f}% (sw={u14['swaps_abc_pct']}%, clk={u14['clock_t_pct']}%) | "
                f"U32={u32['whole_exact_pct']:5.1f}% (sw={u32['swaps_abc_pct']}%, clk={u32['clock_t_pct']}%)"
            )
            print(f"      U14 greedy by op: {ev['unseen_14op_40']['greedy_whole_exact_by_op_pct']}")
            if use_inter:
                print(f"      U14 probe  by op: {ev['unseen_14op_40']['causal_probe_whole_exact_by_op_pct']}")
                print(f"      U32 probe  by op: {ev['unseen_32op_40']['causal_probe_whole_exact_by_op_pct']}")
        print()

    os.makedirs("results", exist_ok=True)
    out_path = "results/exp9d_varlen_nope_wreath.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    run_exp9d(steps=args.steps)
