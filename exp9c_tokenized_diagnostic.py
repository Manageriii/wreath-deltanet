"""
Experiment #9C (v1.2 Diagnostic): Clean Operator/Word Tokenization on Exp 9B
============================================================================
Pure 1-variable follow-up to Exp 9B: keeps the EXACT same 350 training snippets
(seed=101, stdlib omitted), same 4-layer 3:1 Hybrid architecture, same seed=42,
same AdamW(lr=3e-3), same 360-step budget, and same strict greedy evaluation —
changing ONLY raw 256-byte splitting to a clean deterministic SuperBPE-style
Python operator/word tokenizer (lossless round-trip decode == original Exp 8 text).

Tests whether removing raw-byte fragmentation unlocks op_0 variable binding,
wakes up the Dual-Gear Wreath tracker under intermediate state feedback, and
makes `tracker_enabled` outperform `tracker_disabled` on unseen 6-op & 14-op snippets!

Reproduce with one command:
    python3 exp9c_tokenized_diagnostic.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import torch
import torch.nn.functional as F

from exp8_hybrid_text_perplexity import make_stateful_py_snippets
from exp9_intermediate_state_feedback import Hybrid3to1Exp9, make_traced_snippets


# =====================================================================
# 1. Deterministic Lossless SuperBPE-Style Python Operator Tokenizer
# =====================================================================
TOKEN_PATTERN = re.compile(
    r"a, b, c, t = "
    r"|a, b = b, a"
    r"|b, c = c, b"
    r"|t = \(t \+ 1\) % 12"
    r"|t = \(t \+ 2\) % 12"
    r"|t = \(t \+ 5\) % 12"
    r"|# out: "
    r"|, "
    r"|\d+"
    r"|\n"
    r"|,"
)

SPECIAL_TOKENS = [
    "<PAD>",
    "a, b, c, t = ",
    "a, b = b, a",
    "b, c = c, b",
    "t = (t + 1) % 12",
    "t = (t + 2) % 12",
    "t = (t + 5) % 12",
    "# out: ",
    ", ",
    ",",
    "\n",
] + [str(i) for i in range(12)]

TOK2ID = {t: i for i, t in enumerate(SPECIAL_TOKENS)}
ID2TOK = {i: t for i, t in enumerate(SPECIAL_TOKENS)}
PAD_ID = TOK2ID["<PAD>"]
NL_ID = TOK2ID["\n"]
OUT_ID = TOK2ID["# out: "]
VOCAB_SIZE = len(SPECIAL_TOKENS)


def tokenize_str(text: str) -> list[int]:
    pieces = TOKEN_PATTERN.findall(text)
    assert "".join(pieces) == text, f"Non-lossless tokenization on: {text!r}"
    return [TOK2ID[p] for p in pieces]


def detokenize_ids(ids: list[int]) -> str:
    return "".join(ID2TOK[i] for i in ids if i != PAD_ID)


def build_tokenized_snippets(n_samples: int, n_ops: int, seed: int) -> list[dict]:
    """Wraps exact Exp 8 snippets with lossless operator tokens & exact `\n` token indices."""
    raw_items = make_traced_snippets(n_samples, n_ops=n_ops, seed=seed)
    out = []
    for it in raw_items:
        p_ids = tokenize_str(it["prompt"])
        a_ids = tokenize_str(it["answer"])
        full_ids = p_ids + a_ids
        # Every '\n' token in p_ids corresponds to the end of line 0..n_ops
        nl_positions = [idx for idx, tid in enumerate(p_ids) if tid == NL_ID]
        assert len(nl_positions) == n_ops + 1, f"Expected {n_ops+1} newlines, got {len(nl_positions)}"
        out.append(
            {
                "prompt": it["prompt"],
                "answer": it["answer"],
                "prompt_ids": p_ids,
                "answer_ids": a_ids,
                "full_ids": full_ids,
                "trace_pos": nl_positions,
                "trace_states": it["trace_states"],
                "final_state": it["final_state"],
            }
        )
    return out


def make_batch(items: list[dict], batch_size: int, seq_len: int, device: str, rng: torch.Generator):
    idx = torch.randint(0, len(items), (batch_size,), generator=rng).tolist()
    xb = torch.full((batch_size, seq_len), PAD_ID, dtype=torch.long)
    yb = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    ans_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    picked = []
    for b, si in enumerate(idx):
        it = items[si]
        f = it["full_ids"]
        L_in = len(f) - 1
        assert L_in <= seq_len
        xb[b, :L_in] = torch.tensor(f[:-1], dtype=torch.long)
        yb[b, :L_in] = torch.tensor(f[1:], dtype=torch.long)
        p_len = len(it["prompt_ids"])
        ans_mask[b, p_len - 1 : L_in] = True
        picked.append(it)
    return xb.to(device), yb.to(device), ans_mask.to(device), picked


def greedy_generate_batched(
    model: Hybrid3to1Exp9,
    prompt_ids_list: list[list[int]],
    device: str,
    max_new_tokens: int = 10,
    snap_c: int | None = None,
    disable_tracker: bool = False,
) -> list[str]:
    model.eval()
    B = len(prompt_ids_list)
    lengths = [len(p) for p in prompt_ids_list]
    max_p = max(lengths)
    buf = torch.full((B, max_p + max_new_tokens), PAD_ID, dtype=torch.long, device=device)
    for b, p in enumerate(prompt_ids_list):
        buf[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    cur_lens = list(lengths)
    done = [False] * B
    gens: list[list[int]] = [[] for _ in range(B)]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if all(done):
                break
            cur_max = max(cur_lens)
            logits, _ = model(buf[:, :cur_max], snap_c=snap_c, disable_tracker=disable_tracker)
            pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
            next_toks = logits[torch.arange(B, device=device), pos_idx].argmax(dim=-1).tolist()
            for b in range(B):
                if done[b]:
                    continue
                tok = int(next_toks[b])
                gens[b].append(tok)
                if tok == NL_ID:
                    done[b] = True
                else:
                    buf[b, cur_lens[b]] = tok
                    cur_lens[b] += 1

    return [detokenize_ids(g).strip() for g in gens]


def score_answers(preds: list[str], true_states: list[tuple[int, int, int, int]]) -> dict:
    whole_ok, swaps_ok, clk_ok = 0, 0, 0
    n = len(true_states)
    for pred_str, (ta, tb, tc, tt) in zip(preds, true_states):
        if pred_str == f"{ta},{tb},{tc},{tt}":
            whole_ok += 1
        parts = pred_str.split(",")
        if len(parts) == 4:
            if parts[0] == str(ta) and parts[1] == str(tb) and parts[2] == str(tc):
                swaps_ok += 1
            if parts[3] == str(tt):
                clk_ok += 1
    return {
        "whole_exact_pct": round(100.0 * whole_ok / max(1, n), 1),
        "swaps_abc_pct": round(100.0 * swaps_ok / max(1, n), 1),
        "clock_t_pct": round(100.0 * clk_ok / max(1, n), 1),
        "exact_count": f"{whole_ok}/{n}",
    }


def eval_split_full(
    model: Hybrid3to1Exp9,
    items: list[dict],
    device: str,
    snap_c: int | None = None,
    disable_tracker: bool = False,
    eval_probe_by_op: bool = False,
) -> dict:
    n_ops = len(items[0]["trace_pos"]) - 1
    final_preds = greedy_generate_batched(
        model, [it["prompt_ids"] for it in items], device=device, snap_c=snap_c, disable_tracker=disable_tracker
    )
    final_scores = score_answers(final_preds, [it["final_state"] for it in items])

    gen_by_op = {}
    for k in range(n_ops + 1):
        if k == n_ops:
            gen_by_op[f"op_{k}"] = final_scores["whole_exact_pct"]
            continue
        trunc = [it["prompt_ids"][: it["trace_pos"][k] + 1] + [OUT_ID] for it in items]
        k_preds = greedy_generate_batched(
            model, trunc, device=device, snap_c=snap_c, disable_tracker=disable_tracker
        )
        gen_by_op[f"op_{k}"] = score_answers(k_preds, [it["trace_states"][k] for it in items])["whole_exact_pct"]

    out = {
        "final_greedy_generated": final_scores,
        "greedy_whole_exact_by_op_pct": gen_by_op,
    }

    if eval_probe_by_op:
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
        for k in range(n_ops + 1):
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


def get_gate_values(model: Hybrid3to1Exp9) -> dict:
    if model.lin1.n_wreath_heads == 0:
        return {}
    return {
        "lin1_swap_sigmoid": [round(float(torch.sigmoid(v)), 4) for v in model.lin1.wreath_swap_gate.detach().cpu()],
        "lin1_clk_tanh": [round(float(torch.tanh(v)), 4) for v in model.lin1.wreath_clk_gate.detach().cpu()],
        "lin2_swap_sigmoid": [round(float(torch.sigmoid(v)), 4) for v in model.lin2.wreath_swap_gate.detach().cpu()],
        "lin2_clk_tanh": [round(float(torch.tanh(v)), 4) for v in model.lin2.wreath_clk_gate.detach().cpu()],
    }


def run_smoke_test(device: str) -> None:
    exp8_p, exp8_a = make_stateful_py_snippets(10, n_ops=6, seed=101)
    tok_items = build_tokenized_snippets(10, n_ops=6, seed=101)
    for i in range(10):
        assert detokenize_ids(tok_items[i]["prompt_ids"]) == exp8_p[i]
        assert detokenize_ids(tok_items[i]["answer_ids"]) == exp8_a[i]

    torch.manual_seed(42)
    m = Hybrid3to1Exp9(vocab_size=VOCAB_SIZE, d_model=192, n_heads=8, n_wreath_heads=2).to(device)
    b_res = greedy_generate_batched(m, [it["prompt_ids"] for it in tok_items[:4]], device=device, max_new_tokens=6)
    u_res = [greedy_generate_batched(m, [it["prompt_ids"]], device=device, max_new_tokens=6)[0] for it in tok_items[:4]]
    assert b_res == u_res

    before1 = m.lin1.wreath_swap_gate.detach().cpu().clone()
    before2 = m.lin2.wreath_swap_gate.detach().cpu().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.02)
    rng = torch.Generator().manual_seed(42)
    xb, yb, ans_mask, _ = make_batch(tok_items, batch_size=4, seq_len=36, device=device, rng=rng)
    m.train()
    logits, _ = m(xb)
    loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100) + 2.0 * F.cross_entropy(
        logits[ans_mask], yb[ans_mask]
    )
    opt.zero_grad()
    loss.backward()
    assert m.lin1.wreath_swap_gate.grad.abs().sum().item() > 0
    assert m.lin2.wreath_swap_gate.grad.abs().sum().item() > 0
    opt.step()
    assert (m.lin1.wreath_swap_gate.detach().cpu() - before1).abs().sum().item() > 0
    assert (m.lin2.wreath_swap_gate.detach().cpu() - before2).abs().sum().item() > 0
    print(f"SMOKE TEST PASS | Vocab={VOCAB_SIZE} | Lossless Exp8 round-trip OK | Swap gate grads & step-1 move OK")


def run_exp9c(steps: int = 360):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("=" * 96)
    print(f"EXPERIMENT #9C (v1.2): Clean Operator-Tokenized Diagnostic (device={device}, steps={steps})")
    print("=" * 96)
    run_smoke_test(device)

    train_snips = build_tokenized_snippets(350, n_ops=6, seed=101)
    train_fixed_40 = train_snips[:40]
    eval_unseen_6 = build_tokenized_snippets(40, n_ops=6, seed=999)
    eval_unseen_14 = build_tokenized_snippets(40, n_ops=14, seed=2027)
    seq_len = max(len(it["full_ids"]) for it in train_snips)
    batch_size = 24
    print(f"Tokenized length: 6-op full={seq_len} tokens (down from 141 bytes = {141/seq_len:.1f}x shorter!)")

    results = {
        "device": device,
        "steps": steps,
        "vocab_size": VOCAB_SIZE,
        "seq_len_tokens": seq_len,
        "train_snippets": 350,
        "runs": {},
    }

    configs = [
        ("Wreath   | Final-Only", 2, False),
        ("Wreath   | +Intermediate State", 2, True),
        ("DeltaNet | +Intermediate State", 0, True),
    ]

    for run_name, n_w, use_inter in configs:
        torch.manual_seed(42)
        rng = torch.Generator().manual_seed(42)
        model = Hybrid3to1Exp9(vocab_size=VOCAB_SIZE, d_model=192, n_heads=8, n_wreath_heads=n_w).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.02)

        t0 = time.perf_counter()
        model.train()
        for step in range(1, steps + 1):
            xb, yb, ans_mask, picked = make_batch(train_snips, batch_size, seq_len, device, rng)
            logits, reg, h = model(xb, snap_c=None, return_hidden=True)

            ce_snip = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
            ce_ans = F.cross_entropy(logits[ans_mask], yb[ans_mask])
            if use_inter:
                loss_inter = torch.stack(
                    [model.state_probe_loss(h[b], it["trace_pos"], it["trace_states"]) for b, it in enumerate(picked)]
                ).mean()
            else:
                loss_inter = ce_snip.new_zeros(())

            reg_w = 0.01 * max(0.0, (step - steps * 0.5) / max(1.0, steps * 0.5)) if n_w > 0 else 0.0
            loss = ce_snip + 2.0 * ce_ans + (1.0 * loss_inter if use_inter else 0.0) + reg_w * reg
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step in (90, 180, 270, steps):
                print(
                    f"  [{run_name:<30s}] step {step:3d}/{steps} | "
                    f"snip_ce={ce_snip.item():.3f} | ans_ce={ce_ans.item():.3f} | inter_st={loss_inter.item():.3f}"
                )

        if device == "mps":
            torch.mps.synchronize()
        elapsed = round(time.perf_counter() - t0, 1)
        gates = get_gate_values(model)

        modes = [("tracker_enabled_unsnapped", None, False)]
        if n_w > 0:
            modes.append(("tracker_enabled_snapped_C8", 8, False))
            modes.append(("tracker_disabled", None, True))

        evals = {}
        for mode_name, sc, dis in modes:
            evals[mode_name] = {
                "train_fixed_40": eval_split_full(
                    model, train_fixed_40, device, snap_c=sc, disable_tracker=dis, eval_probe_by_op=use_inter
                ),
                "unseen_6op_40": eval_split_full(
                    model, eval_unseen_6, device, snap_c=sc, disable_tracker=dis, eval_probe_by_op=use_inter
                ),
                "unseen_14op_40": eval_split_full(
                    model, eval_unseen_14, device, snap_c=sc, disable_tracker=dis, eval_probe_by_op=use_inter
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
            tr_f = ev["train_fixed_40"]["final_greedy_generated"]
            u6_f = ev["unseen_6op_40"]["final_greedy_generated"]
            u14_f = ev["unseen_14op_40"]["final_greedy_generated"]
            print(
                f"    [{mode_name:<26s}] "
                f"Train40={tr_f['whole_exact_pct']:5.1f}% ({tr_f['exact_count']}) | "
                f"Unseen6={u6_f['whole_exact_pct']:5.1f}% ({u6_f['exact_count']}, sw={u6_f['swaps_abc_pct']}%, clk={u6_f['clock_t_pct']}%) | "
                f"Unseen14={u14_f['whole_exact_pct']:5.1f}% ({u14_f['exact_count']}, sw={u14_f['swaps_abc_pct']}%, clk={u14_f['clock_t_pct']}%)"
            )
            print(f"      Unseen6  greedy by op: {ev['unseen_6op_40']['greedy_whole_exact_by_op_pct']}")
            print(f"      Unseen14 greedy by op: {ev['unseen_14op_40']['greedy_whole_exact_by_op_pct']}")
            if use_inter:
                print(f"      Unseen6  probe  by op: {ev['unseen_6op_40']['causal_probe_whole_exact_by_op_pct']}")
                print(f"      Unseen14 probe  by op: {ev['unseen_14op_40']['causal_probe_whole_exact_by_op_pct']}")
        print()

    os.makedirs("results", exist_ok=True)
    out_path = "results/exp9c_tokenized_diagnostic.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=360)
    args = parser.parse_args()
    run_exp9c(steps=args.steps)
