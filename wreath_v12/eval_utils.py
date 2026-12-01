"""Strict greedy state-tracking evaluation, text/byte PPL, and multi-seed aggregation (wreath_v12)."""

from __future__ import annotations

import math
import statistics
from typing import Any

import torch
import torch.nn.functional as F

from wreath_v12.model import _UNSET
from wreath_v12.tasks import (
    ByteTokenizer,
    assert_no_gold_intermediates,
    compute_trace_positions,
)


def assert_clean_eval_prompt(
    prompt: str,
    tokenizer: Any | None = None,
    prompt_ids: list[int] | None = None,
) -> None:
    """Verifies an evaluation prompt contains zero gold intermediate or leaked `# out:` states."""
    assert_no_gold_intermediates(prompt)
    if tokenizer is not None and prompt_ids is not None:
        decoded = tokenizer.decode(prompt_ids)
        assert_no_gold_intermediates(decoded)


def _decode_generated_row(gen_row: list[int], tokenizer: Any, pad_id: int, eos_id: int | None) -> str:
    kept: list[int] = []
    for tid in gen_row:
        t = int(tid)
        if t == pad_id:
            break
        kept.append(t)
        if eos_id is not None and t == int(eos_id):
            break
    text = tokenizer.decode(kept)
    if "\n" in text:
        text = text.split("\n", 1)[0]
    return text.strip()


def _score_predictions(
    preds: list[str], true_states: list[tuple[int, int, int, int]]
) -> dict[str, Any]:
    whole_ok = 0
    swaps_ok = 0
    clk_ok = 0
    n = len(true_states)
    for pred_str, (ta, tb, tc, tt) in zip(preds, true_states):
        if pred_str == f"{ta},{tb},{tc},{tt}":
            whole_ok += 1
        parts = pred_str.split(",")
        if len(parts) == 4:
            if (
                parts[0].strip() == str(ta)
                and parts[1].strip() == str(tb)
                and parts[2].strip() == str(tc)
            ):
                swaps_ok += 1
            if parts[3].strip() == str(tt):
                clk_ok += 1
    denom = max(1, n)
    return {
        "whole_exact": round(100.0 * whole_ok / denom, 2),
        "swaps_abc": round(100.0 * swaps_ok / denom, 2),
        "clock_t": round(100.0 * clk_ok / denom, 2),
        "exact_count": f"{whole_ok}/{n}",
        "n_samples": n,
    }


def _batched_greedy_strings(
    model: Any,
    prompts_ids: list[list[int]],
    tokenizer: Any,
    max_new_tokens: int,
    tracker_enabled: bool,
    snap_chunk: Any,
    batch_size: int | None,
) -> list[str]:
    pad_id = getattr(tokenizer, "pad_token_id", model.config.pad_token_id)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    bs = len(prompts_ids) if (batch_size is None or batch_size <= 0) else int(batch_size)
    preds: list[str] = []
    for start in range(0, len(prompts_ids), bs):
        chunk = prompts_ids[start : start + bs]
        gen_tensor = model.generate_greedy(
            chunk,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_id,
            tracker_enabled=tracker_enabled,
            snap_chunk=snap_chunk,
            pad_token_id=pad_id,
        )
        for row in gen_tensor.tolist():
            preds.append(_decode_generated_row(row, tokenizer, pad_id, eos_id))
    return preds


@torch.no_grad()
def eval_state_tracking_greedy(
    model: Any,
    samples: list[dict],
    tokenizer: Any,
    device: str | torch.device,
    tracker_enabled: bool = True,
    snap_chunk: int | None = _UNSET,
    check_ops: list[int] | None = None,
    max_new_tokens: int = 12,
    eval_probe: bool = False,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Evaluates state-tracking with strict greedy decoding and zero gold intermediates."""
    if not samples:
        raise ValueError("samples must be non-empty")

    was_training = model.training
    model.eval()
    model.to(device)

    prompt_ids_list: list[list[int]] = []
    reencoded_flags: list[bool] = []
    lines_list: list[list[str]] = []
    for it in samples:
        raw_p_ids = it.get("prompt_ids")
        assert_clean_eval_prompt(it["prompt"], tokenizer=tokenizer, prompt_ids=raw_p_ids)
        enc_ids = [int(t) for t in tokenizer.encode(it["prompt"])]
        reencoded = raw_p_ids is None or [int(t) for t in raw_p_ids] != enc_ids
        p_ids = enc_ids if reencoded else [int(t) for t in raw_p_ids]
        prompt_ids_list.append(p_ids)
        reencoded_flags.append(reencoded)
        if "lines" in it:
            lines_list.append(it["lines"])
        else:
            raw_lines = it["prompt"].split("\n")
            lines_list.append([ln for ln in raw_lines[:-1]])

    final_preds = _batched_greedy_strings(
        model,
        prompt_ids_list,
        tokenizer,
        max_new_tokens=max_new_tokens,
        tracker_enabled=tracker_enabled,
        snap_chunk=snap_chunk,
        batch_size=batch_size,
    )
    final_scores = _score_predictions(final_preds, [it["final_state"] for it in samples])

    sample_ops = [len(lines) - 1 for lines in lines_list]
    all_same_horizon = len(set(sample_ops)) == 1
    if check_ops is None and not all_same_horizon:
        raise ValueError(
            f"Mixed sample horizons {sorted(set(sample_ops))} require explicit check_ops"
        )
    n_ops = sample_ops[0]
    ops_to_check = [n_ops] if check_ops is None else list(check_ops)
    per_op: dict[str, float] = {}

    for k in ops_to_check:
        if k < 0:
            raise ValueError(f"check_ops index {k} must be >= 0")
        if all_same_horizon and k == n_ops:
            per_op[f"op_{k}"] = final_scores["whole_exact"]
            continue
        trunc_ids: list[list[int]] = []
        trunc_states: list[tuple[int, int, int, int]] = []
        for it, lines in zip(samples, lines_list):
            if k >= len(lines):
                continue
            trunc_prompt = "\n".join(lines[: k + 1]) + "\n# out: "
            assert_clean_eval_prompt(trunc_prompt)
            trunc_ids.append(tokenizer.encode(trunc_prompt))
            trunc_states.append(it["trace_states"][k])
        if not trunc_ids:
            max_lines = max(len(lines) for lines in lines_list)
            raise ValueError(f"check_ops index {k} out of range for {max_lines} lines")
        preds_k = _batched_greedy_strings(
            model,
            trunc_ids,
            tokenizer,
            max_new_tokens=max_new_tokens,
            tracker_enabled=tracker_enabled,
            snap_chunk=snap_chunk,
            batch_size=batch_size,
        )
        per_op[f"op_{k}"] = _score_predictions(preds_k, trunc_states)["whole_exact"]

    result: dict[str, Any] = {
        "whole_exact": final_scores["whole_exact"],
        "swaps_abc": final_scores["swaps_abc"],
        "clock_t": final_scores["clock_t"],
        "per_op": per_op,
        "exact_count": final_scores["exact_count"],
        "n_samples": final_scores["n_samples"],
    }

    if eval_probe and getattr(model.config, "enable_probes", False):
        pad_id = getattr(tokenizer, "pad_token_id", model.config.pad_token_id)
        B = len(samples)
        max_p = max(len(p) for p in prompt_ids_list)
        buf = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
        for b, p in enumerate(prompt_ids_list):
            buf[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

        out = model.forward(
            buf,
            tracker_enabled=tracker_enabled,
            snap_chunk=snap_chunk,
            return_probes=True,
        )
        probes = out["probes"]
        pa = probes["a"].argmax(dim=-1)
        pb = probes["b"].argmax(dim=-1)
        pc = probes["c"].argmax(dim=-1)
        pt = probes["t"].argmax(dim=-1)

        probe_per_op: dict[str, float] = {}
        trace_pos_list = [
            (
                compute_trace_positions(lines, p_ids, tokenizer)
                if (reencoded or not it.get("trace_pos"))
                else it["trace_pos"]
            )
            for it, lines, p_ids, reencoded in zip(
                samples, lines_list, prompt_ids_list, reencoded_flags
            )
        ]
        for k in ops_to_check:
            ok_k = 0
            n_k = 0
            for b, (it, tpos) in enumerate(zip(samples, trace_pos_list)):
                if k >= len(tpos) or k >= len(it["trace_states"]):
                    continue
                n_k += 1
                pos = tpos[k]
                pred_tuple = (
                    int(pa[b, pos].item()),
                    int(pb[b, pos].item()),
                    int(pc[b, pos].item()),
                    int(pt[b, pos].item()),
                )
                if pred_tuple == tuple(it["trace_states"][k]):
                    ok_k += 1
            if n_k == 0:
                raise ValueError(f"check_ops index {k} out of range for trace_pos/trace_states")
            probe_per_op[f"op_{k}"] = round(100.0 * ok_k / n_k, 2)
        result["causal_probe_per_op"] = probe_per_op

    if was_training:
        model.train()
    return result


def _compute_token_byte_lengths(seq_ids: list[int], tokenizer: Any | None) -> list[int]:
    """Computes exact per-token UTF-8 byte lengths in O(N) without U+FFFD boundary inflation."""
    n = len(seq_ids)
    if n == 0:
        return []
    if (
        tokenizer is None
        or isinstance(tokenizer, ByteTokenizer)
        or getattr(tokenizer, "bytes_per_id", None) == 1
    ):
        return [1] * n

    single_str: dict[int, str] = {}
    for tid in seq_ids:
        if tid not in single_str:
            single_str[tid] = tokenizer.decode([tid])

    tok_bytes = [0] * n
    i = 0
    while i < n:
        s = single_str[seq_ids[i]]
        if "\ufffd" not in s:
            tok_bytes[i] = len(s.encode("utf-8"))
            i += 1
        else:
            start = i
            best_j = start
            best_str = s
            prev_ufffd = best_str.count("\ufffd")
            for j in range(start + 1, min(n, start + 8)):
                chunk_str = tokenizer.decode(seq_ids[start : j + 1])
                cur_ufffd = chunk_str.count("\ufffd")
                single_ufffd = single_str[seq_ids[j]].count("\ufffd")
                if cur_ufffd < prev_ufffd + single_ufffd:
                    best_j = j
                    best_str = chunk_str
                    prev_ufffd = cur_ufffd
                    if cur_ufffd == 0:
                        break
                else:
                    break
            span_bytes = len(best_str.encode("utf-8"))
            k = best_j - start + 1
            q, r = divmod(span_bytes, k)
            for m in range(k):
                tok_bytes[start + m] = q + (1 if m < r else 0)
            i = best_j + 1
    return tok_bytes


@torch.no_grad()
def eval_text_ppl(
    model: Any,
    token_ids_or_texts: str | list[str] | dict[str, str] | list[int] | torch.Tensor,
    tokenizer: Any | None,
    device: str | torch.device,
    seq_len: int = 160,
    tracker_enabled: bool = True,
    snap_chunk: int | None = _UNSET,
    stride: int | None = None,
    batch_size: int = 4,
    max_windows: int | None = None,
) -> dict[str, Any]:
    """Evaluates token-level and byte-normalized perplexity across texts or token IDs."""
    was_training = model.training
    model.eval()
    model.to(device)

    is_text_input = False
    if isinstance(token_ids_or_texts, torch.Tensor):
        ids = [int(t) for t in token_ids_or_texts.flatten().tolist()]
    elif isinstance(token_ids_or_texts, str):
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing string input")
        ids = tokenizer.encode(token_ids_or_texts)
        is_text_input = True
    elif isinstance(token_ids_or_texts, dict):
        if tokenizer is None:
            raise ValueError("tokenizer is required when passing dict[str, str] input")
        ids = []
        for k in sorted(token_ids_or_texts.keys()):
            ids.extend(tokenizer.encode(token_ids_or_texts[k]))
        is_text_input = True
    elif isinstance(token_ids_or_texts, list):
        if not token_ids_or_texts:
            raise ValueError("token_ids_or_texts cannot be empty")
        if isinstance(token_ids_or_texts[0], str):
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing list[str] input")
            ids = []
            for s in token_ids_or_texts:
                ids.extend(tokenizer.encode(s))
            is_text_input = True
        else:
            ids = [int(t) for t in token_ids_or_texts]
    else:
        raise TypeError(f"Unsupported token_ids_or_texts type: {type(token_ids_or_texts)}")

    if is_text_input and ids:
        bos_id = getattr(tokenizer, "bos_token_id", None)
        if bos_id is not None and ids[0] != int(bos_id):
            ids = [int(bos_id)] + ids

    if len(ids) < 2:
        raise ValueError(f"Need at least 2 tokens to compute perplexity, got {len(ids)}")

    tok_bytes = _compute_token_byte_lengths(ids, tokenizer)
    prefix_bytes = [0] * (len(tok_bytes) + 1)
    for idx, tb in enumerate(tok_bytes):
        prefix_bytes[idx + 1] = prefix_bytes[idx] + tb

    step = seq_len if stride is None else max(1, int(stride))
    full_windows: list[tuple[list[int], list[int], int]] = []
    short_windows: list[tuple[list[int], list[int], int]] = []

    n_pairs = len(ids) - 1
    for start in range(0, n_pairs, step):
        if max_windows is not None and (len(full_windows) + len(short_windows)) >= max_windows:
            break
        end = min(start + seq_len, n_pairs)
        x_win = ids[start:end]
        y_win = ids[start + 1 : end + 1]
        win_bytes = prefix_bytes[end + 1] - prefix_bytes[start + 1]
        if len(x_win) == seq_len:
            full_windows.append((x_win, y_win, win_bytes))
        else:
            short_windows.append((x_win, y_win, win_bytes))

    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    V = int(model.config.vocab_size)

    def _run_batch(win_batch: list[tuple[list[int], list[int], int]]) -> None:
        nonlocal total_nats, total_tokens, total_bytes
        xb = torch.tensor([w[0] for w in win_batch], dtype=torch.long, device=device)
        yb = torch.tensor([w[1] for w in win_batch], dtype=torch.long, device=device)
        out = model.forward(xb, tracker_enabled=tracker_enabled, snap_chunk=snap_chunk)
        logits = out["logits"]
        total_nats += float(
            F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1), reduction="sum").item()
        )
        total_tokens += int(yb.numel())
        for _, _, win_bytes in win_batch:
            total_bytes += win_bytes

    bs = max(1, int(batch_size))
    for i in range(0, len(full_windows), bs):
        _run_batch(full_windows[i : i + bs])
    for sw in short_windows:
        _run_batch([sw])

    safe_tokens = max(1, total_tokens)
    safe_bytes = max(1, total_bytes)
    mean_nats_tok = total_nats / safe_tokens
    mean_nats_byte = total_nats / safe_bytes
    eff_nats_byte = min(mean_nats_byte, 50.0)
    bpb = eff_nats_byte / math.log(2.0)

    if was_training:
        model.train()

    return {
        "token_ppl": math.exp(min(mean_nats_tok, 50.0)),
        "byte_normalized_ppl": 2.0 ** bpb,
        "bpb": bpb,
        "total_bytes": int(total_bytes),
        "total_tokens": int(total_tokens),
        "total_nats": float(total_nats),
        "bytes_per_token": float(total_bytes) / float(safe_tokens),
    }


def aggregate_seed_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Recursively aggregates numeric leaves across seed runs into mean/std/min/max/n."""
    if not runs:
        raise ValueError("runs must be non-empty")

    first = runs[0]
    if isinstance(first, dict):
        return {
            k: aggregate_seed_metrics([r[k] for r in runs if k in r])
            for k in first.keys()
            if all(k in r for r in runs)
        }

    if isinstance(first, (int, float)) and not isinstance(first, bool):
        vals = [float(v) for v in runs]
        n = len(vals)
        return {
            "mean": sum(vals) / n,
            "std": statistics.stdev(vals) if n >= 2 else 0.0,
            "min": min(vals),
            "max": max(vals),
            "n": n,
        }

    return first
