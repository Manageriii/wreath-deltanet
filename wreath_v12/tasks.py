"""Synthetic state-tracking task generators, tokenizers, and split assertions (wreath_v12)."""

from __future__ import annotations

import random
import re
from typing import Protocol, runtime_checkable

import torch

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

TOK2ID = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
ID2TOK = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}

PAD_ID = TOK2ID["<PAD>"]
OUT_ID = TOK2ID["# out: "]
NL_ID = TOK2ID["\n"]
VOCAB_SIZE = len(SPECIAL_TOKENS)  # 23

DEFAULT_TRAIN_SEED = 101
DEFAULT_EVAL_SEEDS: dict[int, int] = {
    6: 999,
    14: 2027,
    32: 3030,
    64: 4040,
    128: 5050,
}

_GOLD_OUT_DIGITS_RE = re.compile(r"#\s*out\s*:\s*\d", re.IGNORECASE)
_OUT_MARKER_RE = re.compile(r"#\s*out\s*:", re.IGNORECASE)
_TRAILING_OUT_RE = re.compile(r"#\s*out\s*:\s*$", re.IGNORECASE)


@runtime_checkable
class TokenizerProtocol(Protocol):
    vocab_size: int
    pad_token_id: int
    eos_token_id: int | None

    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...


class OpLevelTokenizer:
    """Lossless operator-level tokenizer matching exp9c/exp9d (VOCAB_SIZE=23)."""

    vocab_size: int = VOCAB_SIZE
    pad_token_id: int = PAD_ID
    eos_token_id: int = NL_ID

    def encode(self, text: str) -> list[int]:
        pieces = TOKEN_PATTERN.findall(text)
        if "".join(pieces) != text:
            raise ValueError(f"Non-lossless OpLevelTokenizer input: {text!r}")
        return [TOK2ID[p] for p in pieces]

    def decode(self, ids: list[int]) -> str:
        return "".join(ID2TOK[int(i)] for i in ids if int(i) != PAD_ID)


class ByteTokenizer:
    """Lossless UTF-8 byte-level tokenizer (vocab_size=256) matching exp8/exp9."""

    vocab_size: int = 256
    pad_token_id: int = 0
    eos_token_id: int = ord("\n")
    bytes_per_id: int = 1

    def encode(self, text: str) -> list[int]:
        raw = list(text.encode("utf-8"))
        if any(b == self.pad_token_id for b in raw):
            raise ValueError("Input text contains NUL byte reserved for pad_token_id=0")
        return raw

    def decode(self, ids: list[int]) -> str:
        bs = bytes(int(i) for i in ids if int(i) != self.pad_token_id and 0 <= int(i) < 256)
        return bs.decode("utf-8", errors="replace")


def assert_no_gold_intermediates(prompt: str) -> None:
    """Raises ValueError if `prompt` contains gold intermediate or leaked `# out:` answers."""
    if _GOLD_OUT_DIGITS_RE.search(prompt) is not None:
        raise ValueError(
            "Evaluation prompt contains gold '# out: <digits>' intermediate or answer state."
        )
    markers = _OUT_MARKER_RE.findall(prompt)
    if len(markers) > 1:
        raise ValueError("Evaluation prompt contains multiple '# out:' markers.")
    if len(markers) == 1 and _TRAILING_OUT_RE.search(prompt) is None:
        raise ValueError(
            "Evaluation prompt has '# out:' before the end of the prompt."
        )


def assert_disjoint_splits(
    train_items: list[dict], eval_items: list[dict]
) -> None:
    """Raises ValueError if any prompt overlaps between train and eval item lists."""
    train_prompts = {it["prompt"] for it in train_items}
    eval_prompts = {it["prompt"] for it in eval_items}
    overlap = train_prompts & eval_prompts
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} overlapping prompt(s) between train and eval."
        )


def compute_trace_positions(
    lines: list[str], prompt_ids: list[int], tokenizer: TokenizerProtocol
) -> list[int]:
    """Finds causal token indices corresponding to the end of each line in `lines`."""
    if isinstance(tokenizer, OpLevelTokenizer):
        pos = [idx for idx, tid in enumerate(prompt_ids) if tid == NL_ID]
        if len(pos) == len(lines):
            return pos

    # Compute exact char offsets of each '\n' closing line k
    end_chars: list[int] = []
    cursor = 0
    for ln in lines:
        cursor += len(ln) + 1  # +1 for '\n'
        end_chars.append(cursor - 1)

    # Fast O(L) path when per-token decoding sums cleanly to decoded prompt length
    per_tok_lens = [len(tokenizer.decode([tid])) for tid in prompt_ids]
    full_decoded = tokenizer.decode(prompt_ids)
    if sum(per_tok_lens) == len(full_decoded):
        cum_lens: list[int] = []
        acc = 0
        for ln in per_tok_lens:
            acc += ln
            cum_lens.append(acc)
    else:
        cum_lens = [
            len(tokenizer.decode(prompt_ids[: j + 1])) for j in range(len(prompt_ids))
        ]

    trace_pos: list[int] = []
    j = 0
    n_toks = len(cum_lens)
    for ec in end_chars:
        while j < n_toks and cum_lens[j] <= ec:
            j += 1
        if j >= n_toks:
            raise ValueError(
                f"Failed to align trace position for char offset {ec} across {n_toks} tokens"
            )
        trace_pos.append(j)
    return trace_pos


def generate_state_tracking_item(
    n_ops: int,
    rng: random.Random,
    tokenizer: TokenizerProtocol | None = None,
) -> dict:
    """Generates one state-tracking sequence of `n_ops` operations (0..128+)."""
    if n_ops < 0:
        raise ValueError(f"n_ops must be >= 0, got {n_ops}")
    tok = tokenizer if tokenizer is not None else OpLevelTokenizer()

    a, b, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
    clk = rng.randint(0, 11)
    lines = [f"a, b, c, t = {a}, {b}, {c}, {clk}"]
    states: list[tuple[int, int, int, int]] = [(a, b, c, clk)]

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

    prompt = "\n".join(lines) + "\n# out: "
    answer = f"{a},{b},{c},{clk}\n"
    p_ids = tok.encode(prompt)
    a_ids = tok.encode(answer)
    trace_pos = compute_trace_positions(lines, p_ids, tok)

    return {
        "prompt": prompt,
        "answer": answer,
        "prompt_ids": p_ids,
        "answer_ids": a_ids,
        "full_ids": p_ids + a_ids,
        "trace_pos": trace_pos,
        "trace_states": states,
        "final_state": (a, b, c, clk),
        "n_ops": n_ops,
        "lines": lines,
    }


def build_state_tracking_dataset(
    n_samples: int,
    n_ops: int,
    seed: int,
    tokenizer: TokenizerProtocol | None = None,
) -> list[dict]:
    """Builds a deterministic dataset of `n_samples` state-tracking sequences."""
    rng = random.Random(seed)
    tok = tokenizer if tokenizer is not None else OpLevelTokenizer()
    return [generate_state_tracking_item(n_ops, rng, tok) for _ in range(n_samples)]


def sample_varlen_state_batch(
    batch_size: int,
    max_ops: int,
    device: str | torch.device,
    py_rng: random.Random,
    tokenizer: TokenizerProtocol | None = None,
    min_ops: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    """Generates an online variable-length batch `n_ops ~ Uniform{min_ops..max_ops}`."""
    tok = tokenizer if tokenizer is not None else OpLevelTokenizer()
    pad_id = getattr(tok, "pad_token_id", PAD_ID)
    items = [
        generate_state_tracking_item(py_rng.randint(min_ops, max_ops), py_rng, tok)
        for _ in range(batch_size)
    ]

    seq_len = max(len(it["full_ids"]) - 1 for it in items)
    xb = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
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
