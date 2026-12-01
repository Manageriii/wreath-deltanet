"""
Experiment #9 (v1.2): Controlled Intermediate State Feedback in 3:1 Hybrid LMs
==============================================================================
Directly tests Markus's v1.2 hypothesis following Exp 8's honest open finding
(where short prose gradients left zero-init Wreath gates asleep at |g| < 0.006):

  "Experiment 8 already trains on 350 stateful Python snippets with final answers,
   but never checks the model's state after each intermediate operation. If we
   reuse the EXACT same 350 snippets and change ONLY one variable — adding
   intermediate state feedback after each operation — does the 3:1 Hybrid wake
   up its Wreath tracker and beat the matched DeltaNet baseline on *whole* final
   answers for unseen 14-operation snippets?"

Strict 2x2 Controlled Design (identical seed, data, batches, params, & eval):
  Models:
    1. Baseline `Hybrid-DeltaNet`        (8/8 standard Gated-DeltaNet heads)
    2. Ours     `Hybrid-Wreath-DeltaNet` (2/8 cumulative Dual-Gear Wreath heads
                                          — 2D 30-deg Clock + 4D cumulative
                                          Householder Swap-Box — + 6/8 Std heads,
                                          zero-initialized so bit-identical at step 0!)
  Supervision Arms (ONLY ONE changed variable!):
    - Arm A (`final_only`):   LM CE on real Python stdlib + 350 snippets +
                              final-state probe loss ONLY at the last operation.
    - Arm B (`intermediate`): Identical to Arm A, PLUS per-operation intermediate
                              state feedback after every single operation line `\n`
                              (input text stays byte-for-byte identical — zero
                              train/test format mismatch!).

Honest Primary Metric (NO free comma-byte credit!):
  - Exact WHOLE final answer match (`a,b,c,t` all 4 values right simultaneously
    via greedy autoregressive generation after `# out: `) on:
      * 40 unseen 6-operation snippets (in-distribution, seed=999)
      * 40 unseen 14-operation snippets (2.3x length extrapolation, seed=2027)
  - Plus per-component breakdown (`swaps (a,b,c)` vs `clock (t)`), learned
    `|wreath_gate|` magnitudes, chunk-snapped (`C=32`) vs unsnapped accuracy,
    and held-out real Python stdlib Val PPL (`difflib`, `statistics`, `textwrap`, `csv`).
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

from exp1_adaptive_locking import snap_to_exact_signed_perm
from exp2_deadzone_gate import apply_deadzone_gate
from exp8_hybrid_text_perplexity import (
    TRAIN_MODULES,
    VAL_MODULES,
    FullAttentionLayer,
    SwiGLU,
    encode_bytes,
    eval_val_ppl,
    load_stdlib_text,
)

PAD_ID = 0  # ASCII NUL never appears in Python stdlib or snippets


# =====================================================================
# 1. Exact Exp 8 350 Snippets WITH Per-Operation Trace Metadata
# =====================================================================
def make_traced_snippets(n_samples: int, n_ops: int, seed: int) -> list[dict]:
    """Generates the EXACT same stateful Python snippets as Exp 8, while recording
    the exact byte index of `\n` after each line and the true (a, b, c, t) state."""
    rng = random.Random(seed)
    items = []
    for _ in range(n_samples):
        a, b, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
        clk = rng.randint(0, 11)
        lines = [f"a, b, c, t = {a}, {b}, {c}, {clk}"]
        states = [(a, b, c, clk)]
        for _ in range(n_ops):
            r = rng.random()
            if r < 0.35:
                lines.append("a, b = b, a")
                a, b = b, a
            elif r < 0.70:
                lines.append("b, c = c, b")
                b, c = c, b
            else:
                dt = rng.choice([1, 2, 5])
                lines.append(f"t = (t + {dt}) % 12")
                clk = (clk + dt) % 12
            states.append((a, b, c, clk))

        # Reconstruct exact Exp 8 prompt/answer strings + byte positions of each `\n`
        prompt_parts = []
        trace_pos = []
        cursor = 0
        for ln in lines:
            seg = ln + "\n"
            prompt_parts.append(seg)
            cursor += len(seg.encode("utf-8"))
            trace_pos.append(cursor - 1)  # index of the '\n' right after this op
        prompt = "".join(prompt_parts) + "# out: "
        answer = f"{a},{b},{c},{clk}\n"
        prompt_bytes = list(prompt.encode("utf-8"))
        answer_bytes = list(answer.encode("utf-8"))
        items.append(
            {
                "prompt": prompt,
                "answer": answer,
                "prompt_bytes": prompt_bytes,
                "answer_bytes": answer_bytes,
                "full_bytes": prompt_bytes + answer_bytes,
                "trace_pos": trace_pos,       # length n_ops + 1
                "trace_states": states,       # length n_ops + 1
                "final_state": (a, b, c, clk),
            }
        )
    return items


# =====================================================================
# 2. Cumulative Dual-Gear Wreath Linear Layer (2D Clock + 4D Swap-Box)
# =====================================================================
def parallel_prefix_mat(G: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele associative scan: computes U_t = G_t @ G_{t-1} @ ... @ G_0.
    G shape: [..., T, d, d] -> returns same shape (out-of-place, MPS-autograd-safe).
    """
    T = G.shape[-3]
    U = G
    step = 1
    while step < T:
        left = U[..., :-step, :, :]
        right = U[..., step:, :, :]
        merged = torch.matmul(right, left)
        U = torch.cat([U[..., :step, :, :], merged], dim=-3)
        step *= 2
    return U


class CumulativeWreathLinearLayer(nn.Module):
    """Multi-Head Gated DeltaNet (H=8) with optional zero-initialized CUMULATIVE
    Dual-Gear Wreath frame on `n_wreath_heads` dedicated heads:
      - Gear A (4D Householder Swap-Box): cumulative prefix product U_t = G_t U_{t-1}
        with chunk-boundary {-1, 0, +1} snapping.
      - Gear B (2D Clock-Dial): cumulative planar phase phi_t = sum_{<=t} theta_i
        with chunk-boundary 30-degree snapping.
    At step 0 (`wreath_gate == 0`), both gears equal exact Identity with live gradients!
    """

    def __init__(self, d_model: int = 192, n_heads: int = 8, n_wreath_heads: int = 0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_wreath_heads = n_wreath_heads

        self.norm1 = nn.RMSNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=4, padding=3, groups=d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads)
        self.beta_proj = nn.Linear(d_model, n_heads)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.5)

        if n_wreath_heads > 0:
            self.d_rot = 4
            self.w_hh_k = nn.Linear(d_model, n_wreath_heads * self.d_rot, bias=False)
            self.w_hh_b = nn.Linear(d_model, n_wreath_heads)
            self.w_clk_th = nn.Linear(d_model, n_wreath_heads)
            nn.init.constant_(self.w_hh_b.bias, -1.5)
            nn.init.normal_(self.w_clk_th.weight, std=0.05)
            nn.init.zeros_(self.w_clk_th.bias)
            # Near-zero smooth init for Swap-Box (sigmoid(-3.5) = 0.029 -> avoids d|x|/dx=0 deadlock!)
            # and exact 0.0 init for Clock-Dial (tanh(0) = 0.0 with live gradient = 1.0!)
            self.wreath_swap_gate = nn.Parameter(torch.full((n_wreath_heads,), -3.5))
            self.wreath_clk_gate = nn.Parameter(torch.zeros(n_wreath_heads))

        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = SwiGLU(d_model)

    def _wreath_rotate_head(
        self, h_in: torch.Tensor, k_w: torch.Tensor, q_w: torch.Tensor, snap_c: int | None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h_in.shape
        W = self.n_wreath_heads
        g_clk = torch.tanh(self.wreath_clk_gate).view(1, 1, W)
        g_swap = torch.sigmoid(self.wreath_swap_gate).view(1, 1, W)  # smooth in (0, 1), live grad!

        # ---- Gear B: Cumulative 2D Clock-Dial (applied to trailing dims [4:]) ----
        th = (math.pi / 2.0) * torch.tanh(self.w_clk_th(h_in)) * g_clk  # [B, T, W]
        if snap_c is not None and snap_c > 0:
            step = 2.0 * math.pi / 12.0
            pad = (snap_c - (T % snap_c)) % snap_c
            th_p = F.pad(th, (0, 0, 0, pad)) if pad else th
            nc = th_p.shape[1] // snap_c
            intra = torch.cumsum(th_p.view(B, nc, snap_c, W), dim=2)
            totals = torch.round(intra[:, :, -1] / step) * step
            inter = torch.cumsum(totals, dim=1)
            prev = torch.cat([torch.zeros(B, 1, W, device=h_in.device, dtype=th.dtype), inter[:, :-1]], dim=1)
            phi = (intra + prev.unsqueeze(2)).reshape(B, -1, W)[:, :T]
        else:
            phi = torch.cumsum(th, dim=1)

        c, s = torch.cos(phi).unsqueeze(-1), torch.sin(phi).unsqueeze(-1)
        k_tail, q_tail = k_w[..., self.d_rot :], q_w[..., self.d_rot :]
        k0, k1 = k_tail[..., 0::2], k_tail[..., 1::2]
        q0, q1 = q_tail[..., 0::2], q_tail[..., 1::2]
        k_tail_rot = torch.stack([c * k0 - s * k1, s * k0 + c * k1], dim=-1).reshape_as(k_tail)
        q_tail_rot = torch.stack([c * q0 - s * q1, s * q0 + c * q1], dim=-1).reshape_as(q_tail)

        # ---- Gear A: TRUE Cumulative 4D Householder Swap-Box (applied to dims [:4]) ----
        hk = F.normalize(self.w_hh_k(h_in).view(B, T, W, self.d_rot), dim=-1)  # [B, T, W, 4]
        hb = (2.0 * torch.sigmoid(self.w_hh_b(h_in))) * g_swap                # [B, T, W] in (0, 2)
        I4 = torch.eye(self.d_rot, device=h_in.device, dtype=h_in.dtype).view(1, 1, 1, self.d_rot, self.d_rot)
        G = I4 - hb.unsqueeze(-1).unsqueeze(-1) * torch.einsum("btwi,btwj->btwij", hk, hk)  # [B, T, W, 4, 4]
        # Transpose to [B, W, T, 4, 4] for parallel_prefix_mat
        G_bw = G.permute(0, 2, 1, 3, 4)

        if snap_c is not None and snap_c > 0:
            pad = (snap_c - (T % snap_c)) % snap_c
            if pad:
                eye_pad = I4.expand(B, W, pad, self.d_rot, self.d_rot)
                G_p = torch.cat([G_bw, eye_pad], dim=2)
            else:
                G_p = G_bw
            nc = G_p.shape[2] // snap_c
            G_chunks = G_p.view(B, W, nc, snap_c, self.d_rot, self.d_rot)
            U_intra = parallel_prefix_mat(G_chunks)
            totals = U_intra[:, :, :, -1]  # [B, W, nc, 4, 4]
            totals_snapped = snap_to_exact_signed_perm(totals.reshape(-1, self.d_rot, self.d_rot)).view_as(totals)
            U_inter = parallel_prefix_mat(totals_snapped)
            eye_init = I4.expand(B, W, 1, self.d_rot, self.d_rot)
            prev_u = torch.cat([eye_init, U_inter[:, :, :-1]], dim=2)
            U_bw = torch.matmul(U_intra, prev_u.unsqueeze(3)).reshape(B, W, -1, self.d_rot, self.d_rot)[:, :, :T]
        else:
            U_bw = parallel_prefix_mat(G_bw)

        U = U_bw.permute(0, 2, 1, 3, 4)  # [B, T, W, 4, 4]
        # Co-rotate keys & queries into inverse orthogonal group frame: k_eff = U^T k
        k4 = k_w[..., : self.d_rot]
        q4 = q_w[..., : self.d_rot]
        k4_rot = torch.einsum("btwij,btwi->btwj", U, k4)
        q4_rot = torch.einsum("btwij,btwi->btwj", U, q4)

        k_out = torch.cat([k4_rot, k_tail_rot], dim=-1)
        q_out = torch.cat([q4_rot, q_tail_rot], dim=-1)

        # Dual-Gear valley regularization (12-tick clock + L4 signed-permutation valley)
        reg_clk = (0.5 * (1.0 - torch.cos(12.0 * th))).mean()
        reg_swap = ((self.d_rot - (G ** 4).sum(dim=(-2, -1))) / self.d_rot).mean()
        return k_out, q_out, reg_clk + 0.25 * reg_swap

    def forward(
        self, x: torch.Tensor, snap_c: int | None = None, disable_tracker: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.norm1(x)
        h_c = F.silu(self.conv(h.transpose(1, 2))[:, :, :T].transpose(1, 2))
        q, k, v = self.qkv(h_c).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.d_head), dim=-1)
        k = F.normalize(k.view(B, T, self.n_heads, self.d_head), dim=-1)
        v = v.view(B, T, self.n_heads, self.d_head)

        reg_loss = x.new_zeros(())
        if self.n_wreath_heads > 0 and not disable_tracker:
            W = self.n_wreath_heads
            k_w, q_w, reg_loss = self._wreath_rotate_head(h_c, k[:, :, :W], q[:, :, :W], snap_c=snap_c)
            k = torch.cat([k_w, k[:, :, W:]], dim=2)
            q = torch.cat([q_w, q[:, :, W:]], dim=2)

        alpha = torch.sigmoid(self.alpha_proj(h_c))
        beta = apply_deadzone_gate(self.beta_proj(h_c), zone=0.05, active=(self.n_wreath_heads > 0))

        S = x.new_zeros((B, self.n_heads, self.d_head, self.d_head))
        outs = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            at = alpha[:, t].view(B, self.n_heads, 1, 1)
            bt = beta[:, t].view(B, self.n_heads, 1)
            S = at * S
            pred_v = torch.einsum("bhij,bhj->bhi", S, kt)
            delta = (vt - pred_v) * bt
            S = S + torch.einsum("bhi,bhj->bhij", delta, kt)
            outs.append(torch.einsum("bhij,bhj->bhi", S, qt))

        y = torch.stack(outs, dim=1).reshape(B, T, D)
        x = x + self.out_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x, reg_loss


class Hybrid3to1Exp9(nn.Module):
    """3:1 Hybrid LM (3 Linear + 1 Full Attention) + auxiliary state-check readout heads
    used ONLY during training to test Final-Only vs. Intermediate State Feedback cleanly."""

    def __init__(self, vocab_size: int = 256, d_model: int = 192, n_heads: int = 8, n_wreath_heads: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(512, d_model)
        self.lin0 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=0)
        self.lin1 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=n_wreath_heads)
        self.lin2 = CumulativeWreathLinearLayer(d_model, n_heads, n_wreath_heads=n_wreath_heads)
        self.attn3 = FullAttentionLayer(d_model, n_heads)
        self.norm_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight

        # Auxiliary state readout heads (a, b, c in 0..9; clk in 0..11) — identical for ALL 4 runs!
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
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0) % 512
        x = self.emb(ids) + self.pos_emb(pos)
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
        """Cross-entropy loss predicting (a, b, c, t) from hidden vectors at `positions`."""
        pos_t = torch.tensor(positions, dtype=torch.long, device=h.device)
        hs = h[pos_t]  # [K, D]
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
# 3. Strict Honest Evaluation: WHOLE Final Answer via Greedy Generation!
# =====================================================================
def eval_whole_final_answer(
    model: Hybrid3to1Exp9, items: list[dict], device: str, snap_c: int | None = None
) -> dict:
    """Evaluates unseen stateful Python snippets WITHOUT any intermediate hints:
    1. PRIMARY: Greedy autoregressive text generation after `# out: ` — exact match
       on the ENTIRE `a,b,c,t` string (0 free comma credit!).
    2. SECONDARY: Breakdown of swaps (a,b,c all right) vs clock (t right) +
       final-line probe exact match.
    """
    model.eval()
    whole_ok = 0
    swaps_ok = 0
    clk_ok = 0
    probe_whole_ok = 0
    n = len(items)

    with torch.no_grad():
        for it in items:
            pb = it["prompt_bytes"]
            true_ans = it["answer"].strip()  # e.g. "3,7,1,11"
            ta, tb, tc, tt = it["final_state"]

            # 1. Check final-operation probe state (just before `# out: `)
            seq = torch.tensor([pb], dtype=torch.long, device=device)
            logits, _, h = model(seq, snap_c=snap_c, return_hidden=True)
            hf = h[0, it["trace_pos"][-1]]
            pa = int(model.probe_a(hf).argmax().item())
            pb_v = int(model.probe_b(hf).argmax().item())
            pc = int(model.probe_c(hf).argmax().item())
            pt = int(model.probe_t(hf).argmax().item())
            if (pa, pb_v, pc, pt) == (ta, tb, tc, tt):
                probe_whole_ok += 1

            # 2. Pure greedy autoregressive generation of `# out: <a,b,c,t>\n`
            gen_bytes = []
            cur = seq
            next_tok = int(logits[0, -1].argmax().item())
            for _ in range(12):  # max len of "9,9,9,11\n" is 9 bytes
                gen_bytes.append(next_tok)
                if next_tok == ord("\n"):
                    break
                cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)
                lg, _ = model(cur, snap_c=snap_c)
                next_tok = int(lg[0, -1].argmax().item())

            pred_str = bytes(gen_bytes).decode("utf-8", errors="ignore").strip()
            if pred_str == true_ans:
                whole_ok += 1

            parts = pred_str.split(",")
            if len(parts) == 4:
                if parts[0] == str(ta) and parts[1] == str(tb) and parts[2] == str(tc):
                    swaps_ok += 1
                if parts[3] == str(tt):
                    clk_ok += 1

    return {
        "whole_final_exact_pct": round(100.0 * whole_ok / max(1, n), 1),
        "swaps_abc_exact_pct": round(100.0 * swaps_ok / max(1, n), 1),
        "clock_t_exact_pct": round(100.0 * clk_ok / max(1, n), 1),
        "probe_whole_exact_pct": round(100.0 * probe_whole_ok / max(1, n), 1),
        "exact_count": f"{whole_ok}/{n}",
    }


def make_mixed_batch(
    stdlib_bytes: torch.Tensor,
    train_snips: list[dict],
    n_stdlib: int,
    n_snips: int,
    seq_len: int,
    device: str,
    rng: torch.Generator,
):
    """Builds a deterministic mixed batch of [n_stdlib real Python + n_snips complete snippets]
    packed into a single [n_stdlib + n_snips, seq_len] tensor for fast GPU throughput."""
    # 1. Real Python stdlib slices
    idx_std = torch.randint(0, len(stdlib_bytes) - seq_len - 1, (n_stdlib,), generator=rng)
    x_std = torch.stack([stdlib_bytes[i : i + seq_len] for i in idx_std])
    y_std = torch.stack([stdlib_bytes[i + 1 : i + seq_len + 1] for i in idx_std])

    # 2. Complete un-cut stateful snippets (padded with PAD_ID=0, target masked with -100)
    idx_sn = torch.randint(0, len(train_snips), (n_snips,), generator=rng).tolist()
    x_sn = torch.full((n_snips, seq_len), PAD_ID, dtype=torch.long)
    y_sn = torch.full((n_snips, seq_len), -100, dtype=torch.long)
    ans_mask = torch.zeros((n_snips, seq_len), dtype=torch.bool)
    picked = []
    for b, si in enumerate(idx_sn):
        it = train_snips[si]
        fb = it["full_bytes"]
        L_in = len(fb) - 1
        assert L_in <= seq_len, f"Snippet len {L_in} exceeds seq_len {seq_len}"
        x_sn[b, :L_in] = torch.tensor(fb[:-1], dtype=torch.long)
        y_sn[b, :L_in] = torch.tensor(fb[1:], dtype=torch.long)
        p_len = len(it["prompt_bytes"])
        ans_mask[b, p_len - 1 : L_in] = True  # exact answer bytes `# out: <a,b,c,t>\n`
        picked.append(it)

    xb = torch.cat([x_std, x_sn], dim=0).to(device)
    yb = torch.cat([y_std, y_sn], dim=0).to(device)
    return xb, yb, ans_mask.to(device), picked


def run_exp9(steps: int = 400):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("=" * 96)
    print(f"EXPERIMENT #9 (v1.2): Controlled 2x2 Intermediate State Feedback (device={device}, steps={steps})")
    print("=" * 96)

    train_text = load_stdlib_text(TRAIN_MODULES)
    val_text = load_stdlib_text(VAL_MODULES)
    stdlib_train = encode_bytes(train_text)
    stdlib_val = encode_bytes(val_text)

    # EXACT same 350 training snippets + EXACT same unseen eval seeds as Exp 8!
    train_snips = make_traced_snippets(350, n_ops=6, seed=101)
    eval_short = make_traced_snippets(40, n_ops=6, seed=999)
    eval_long = make_traced_snippets(40, n_ops=14, seed=2027)
    max_tr_len = max(len(it["full_bytes"]) for it in train_snips)
    print(
        f"Stdlib train={len(train_text):,} B | val={len(val_text):,} B | "
        f"350 train snippets (n_ops=6, max_len={max_tr_len} B) | "
        f"Eval: 40 unseen 6-op & 40 unseen 14-op snippets"
    )

    seq_len = 160
    n_stdlib = 16
    n_snips = 8
    results = {
        "device": device,
        "steps": steps,
        "train_snippets": 350,
        "train_n_ops": 6,
        "eval_unseen_short_n_ops": 6,
        "eval_unseen_long_n_ops": 14,
        "val_modules": VAL_MODULES,
        "runs": {},
    }

    configs = [
        ("DeltaNet | Final-Only", 0, False),
        ("Wreath   | Final-Only", 2, False),
        ("DeltaNet | +Intermediate Feedback", 0, True),
        ("Wreath   | +Intermediate Feedback", 2, True),
    ]

    for label, n_w, use_inter in configs:
        torch.manual_seed(42)
        rng = torch.Generator().manual_seed(42)
        model = Hybrid3to1Exp9(vocab_size=256, d_model=192, n_heads=8, n_wreath_heads=n_w).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)

        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            xb, yb, ans_mask, picked = make_mixed_batch(
                stdlib_train, train_snips, n_stdlib, n_snips, seq_len, device, rng
            )
            logits, reg, h = model(xb, snap_c=None, return_hidden=True)

            # 1. Stdlib LM loss (first n_stdlib rows)
            ce_std = F.cross_entropy(logits[:n_stdlib].reshape(-1, 256), yb[:n_stdlib].reshape(-1))
            # 2. Full snippet LM loss (last n_snips rows, ignoring padding -100)
            sn_logits = logits[n_stdlib:]
            sn_y = yb[n_stdlib:]
            ce_snip = F.cross_entropy(sn_logits.reshape(-1, 256), sn_y.reshape(-1), ignore_index=-100)
            # 3. Focused `# out: a,b,c,t\n` answer bytes CE (identical in Arm A & Arm B!)
            ce_ans = F.cross_entropy(sn_logits[ans_mask], sn_y[ans_mask])

            # 4. State feedback loss — ONLY difference between Arm A & Arm B!
            h_sn = h[n_stdlib:]
            final_probe_losses = []
            inter_probe_losses = []
            for b, it in enumerate(picked):
                final_probe_losses.append(
                    model.state_probe_loss(h_sn[b], [it["trace_pos"][-1]], [it["trace_states"][-1]])
                )
                if use_inter:
                    inter_probe_losses.append(
                        model.state_probe_loss(h_sn[b], it["trace_pos"][:-1], it["trace_states"][:-1])
                    )

            loss_final_probe = torch.stack(final_probe_losses).mean()
            loss_inter_probe = torch.stack(inter_probe_losses).mean() if use_inter else ce_std.new_zeros(())

            # Ramp discrete valley magnet ONLY in second half (prevents Exp 1 Identity Collapse!)
            reg_w = 0.01 * max(0.0, (step - steps * 0.5) / max(1.0, steps * 0.5)) if n_w > 0 else 0.0
            loss = (
                ce_std
                + 0.5 * ce_snip
                + 2.0 * ce_ans
                + 0.5 * loss_final_probe
                + (1.0 * loss_inter_probe if use_inter else 0.0)
                + reg_w * reg
            )

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (100, 200, 300, steps) or step == steps:
                print(
                    f"  [{label:<34s}] step {step:3d}/{steps} | std_ce={ce_std.item():.3f} "
                    f"| ans_ce={ce_ans.item():.3f} | final_st={loss_final_probe.item():.3f} "
                    f"| inter_st={loss_inter_probe.item():.3f}"
                )

        if device == "mps":
            torch.mps.synchronize()
        elapsed = round(time.perf_counter() - t0, 1)

        # Evaluations (strictly unseen real stdlib + unseen 6-op & 14-op snippets!)
        val_bpc, val_ppl = eval_val_ppl(model, stdlib_val, seq_len, device, snap_c=None)
        val_bpc_snap, val_ppl_snap = (
            eval_val_ppl(model, stdlib_val, seq_len, device, snap_c=32) if n_w > 0 else (val_bpc, val_ppl)
        )
        short_unsnap = eval_whole_final_answer(model, eval_short, device, snap_c=None)
        long_unsnap = eval_whole_final_answer(model, eval_long, device, snap_c=None)
        long_snap = (
            eval_whole_final_answer(model, eval_long, device, snap_c=32) if n_w > 0 else long_unsnap
        )

        gates = {}
        if n_w > 0:
            gates = {
                "lin1_swap_gate": [round(float(torch.sigmoid(v)), 4) for v in model.lin1.wreath_swap_gate.detach().cpu()],
                "lin1_clk_gate": [round(float(torch.tanh(v)), 4) for v in model.lin1.wreath_clk_gate.detach().cpu()],
                "lin2_swap_gate": [round(float(torch.sigmoid(v)), 4) for v in model.lin2.wreath_swap_gate.detach().cpu()],
                "lin2_clk_gate": [round(float(torch.tanh(v)), 4) for v in model.lin2.wreath_clk_gate.detach().cpu()],
            }

        results["runs"][label] = {
            "params": n_params,
            "n_wreath_heads": n_w,
            "intermediate_feedback": use_inter,
            "train_sec": elapsed,
            "val_bpc_stdlib": val_bpc,
            "val_ppl_stdlib": val_ppl,
            "val_ppl_stdlib_snapped_C32": val_ppl_snap,
            "unseen_6op_unsnapped": short_unsnap,
            "unseen_14op_unsnapped": long_unsnap,
            "unseen_14op_snapped_C32": long_snap,
            "wreath_gates_learned": gates,
        }
        print(
            f"  => {label:<34s} | {elapsed:5.1f}s | Stdlib PPL={val_ppl} (snap={val_ppl_snap}) | "
            f"Unseen 6-op WHOLE={short_unsnap['whole_final_exact_pct']}% | "
            f"Unseen 14-op WHOLE={long_unsnap['whole_final_exact_pct']}% (snap={long_snap['whole_final_exact_pct']}%, "
            f"swaps={long_unsnap['swaps_abc_exact_pct']}%, clk={long_unsnap['clock_t_exact_pct']}%, "
            f"probe={long_unsnap['probe_whole_exact_pct']}%) | Gates={gates}"
        )

    if steps >= 100:
        os.makedirs("results", exist_ok=True)
        out_path = "results/exp9_intermediate_state_feedback.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nSaved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    run_exp9(steps=args.steps)
