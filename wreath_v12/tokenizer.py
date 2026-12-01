"""Unified lossless Byte/BPE/SuperBPE/Operator-Atomic tokenizers (wreath_v12)."""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

VALID_MODES: tuple[str, ...] = ("byte", "bpe", "superbpe", "superbpe_op_atomic")
SPECIAL_TOKENS: tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>")
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
_SPECIAL_ID_SET = frozenset({PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID})

MULTI_CHAR_ATOMICS: tuple[str, ...] = (
    "a, b, c, t = ",
    "a, b = b, a",
    "b, c = c, b",
    "t = (t + 1) % 12",
    "t = (t + 2) % 12",
    "t = (t + 5) % 12",
    "# out: ",
    ", ",
    "10",
    "11",
)
SINGLE_CHAR_ATOMICS: tuple[str, ...] = (
    "\n",
    ",",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
)

ATOMIC_RE = re.compile(
    r"a, b, c, t = "
    r"|a, b = b, a"
    r"|b, c = c, b"
    r"|t = \(t \+ 1\) % 12"
    r"|t = \(t \+ 2\) % 12"
    r"|t = \(t \+ 5\) % 12"
    r"|# out: "
    r"|\n"
    r"|, "
    r"|,"
    r"|10|11|[0-9]"
)

_TOKENIZER_FORMAT_VERSION = "wreath_v12_tokenizer_1"
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_USER_PATH_RE = re.compile(
    "|".join(
        [
            "/" + "Us" + "ers/",
            "/" + "ho" + "me/",
            "C:" + "\\\\" + "+Us" + "ers" + "\\\\" + "+",
            "C:" + "/" + "Us" + "ers" + "/",
        ]
    ),
    flags=re.IGNORECASE,
)


def _assert_privacy_clean(payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, sort_keys=True)
    if _USER_PATH_RE.search(serialized) is not None:
        raise ValueError("Privacy guard rejected local user path in serialized tokenizer.")
    for match in _EMAIL_RE.findall(serialized):
        if not match.endswith("@users.noreply.github.com"):
            raise ValueError("Privacy guard rejected personal email in serialized tokenizer.")


def _normalize_corpus(corpus: Iterable[str] | dict[str, str]) -> list[str]:
    if isinstance(corpus, dict):
        return [str(corpus[k]) for k in sorted(corpus.keys()) if corpus[k]]
    return [str(x) for x in corpus if x]


def _build_base_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
    for ch in pre_tokenizers.ByteLevel.alphabet():
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def _build_byte_level_tokenizer(
    vocab: dict[str, int],
    merges: list[tuple[str, str]] | None = None,
    *,
    use_regex: bool = False,
) -> Tokenizer:
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges or []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=use_regex)
    tok.decoder = decoders.ByteLevel()
    return tok


def _strip_added_tokens(tok: Tokenizer) -> tuple[Tokenizer, dict[str, Any]]:
    data = json.loads(tok.to_str())
    data["added_tokens"] = []
    clean_tok = Tokenizer.from_str(json.dumps(data))
    return clean_tok, data


def _train_stage1_bpe(
    texts: list[str],
    vocab_size: int,
    min_frequency: int,
) -> tuple[Tokenizer, dict[str, Any]]:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        min_frequency=int(min_frequency),
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts or [" "], trainer=trainer)
    return _strip_added_tokens(tok)


def _build_id2tok(vocab: dict[str, int]) -> list[str]:
    id2tok = [""] * len(vocab)
    for tok, idx in vocab.items():
        id2tok[int(idx)] = tok
    return id2tok


def _run_stage2_merges(
    tok_s1: Tokenizer,
    text_counts: Counter[str],
    vocab: dict[str, int],
    target_vocab_size: int,
    min_frequency: int,
    max_superword_len: int,
) -> tuple[dict[str, int], list[str], list[tuple[str, str]]]:
    id2tok = _build_id2tok(vocab)
    if len(vocab) >= target_vocab_size or not text_counts:
        return vocab, id2tok, []

    unique_texts = list(text_counts.keys())
    encoded = tok_s1.encode_batch(unique_texts, add_special_tokens=False)

    seq_freq_map: dict[tuple[int, ...], int] = defaultdict(int)
    for txt, enc in zip(unique_texts, encoded):
        if len(enc.ids) >= 2:
            seq_freq_map[tuple(enc.ids)] += text_counts[txt]

    if not seq_freq_map:
        return vocab, id2tok, []

    seqs: list[list[int]] = [list(k) for k in seq_freq_map.keys()]
    freqs: list[int] = list(seq_freq_map.values())

    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_to_seqs: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
    for idx, (seq, freq) in enumerate(zip(seqs, freqs)):
        for p in zip(seq, seq[1:]):
            pair_counts[p] += freq
            pair_to_seqs[p].add(idx)

    def _is_valid_pair(id_a: int, id_b: int) -> bool:
        a_s = id2tok[id_a]
        b_s = id2tok[id_b]
        if "Ċ" in a_s or "Ċ" in b_s:
            return False
        ab_s = a_s + b_s
        if len(ab_s) > max_superword_len:
            return False
        if ab_s in vocab:
            return False
        return True

    heap: list[tuple[int, int, int]] = []
    for (id_a, id_b), cnt in pair_counts.items():
        if cnt >= min_frequency and _is_valid_pair(id_a, id_b):
            heapq.heappush(heap, (-cnt, id_a, id_b))

    stage2_merges: list[tuple[str, str]] = []
    while heap and len(vocab) < target_vocab_size:
        neg_cnt, id_a, id_b = heapq.heappop(heap)
        cnt = -neg_cnt
        pair = (id_a, id_b)
        cur_cnt = pair_counts.get(pair, 0)
        if cur_cnt != cnt or cur_cnt < min_frequency:
            continue
        if not _is_valid_pair(id_a, id_b):
            continue

        a_s = id2tok[id_a]
        b_s = id2tok[id_b]
        ab_s = a_s + b_s
        new_id = len(vocab)
        vocab[ab_s] = new_id
        id2tok.append(ab_s)
        stage2_merges.append((a_s, b_s))

        affected = list(pair_to_seqs.get(pair, ()))
        dirty_pairs: set[tuple[int, int]] = set()
        for seq_idx in affected:
            old_seq = seqs[seq_idx]
            freq = freqs[seq_idx]

            old_pairs = Counter(zip(old_seq, old_seq[1:]))
            for p, p_cnt in old_pairs.items():
                pair_counts[p] -= p_cnt * freq
                if pair_counts[p] <= 0:
                    pair_counts.pop(p, None)
                pair_to_seqs[p].discard(seq_idx)
                dirty_pairs.add(p)

            new_seq: list[int] = []
            i = 0
            n = len(old_seq)
            while i < n:
                if i + 1 < n and old_seq[i] == id_a and old_seq[i + 1] == id_b:
                    new_seq.append(new_id)
                    i += 2
                else:
                    new_seq.append(old_seq[i])
                    i += 1
            seqs[seq_idx] = new_seq

            new_pairs = Counter(zip(new_seq, new_seq[1:]))
            for p, p_cnt in new_pairs.items():
                pair_counts[p] += p_cnt * freq
                pair_to_seqs[p].add(seq_idx)
                dirty_pairs.add(p)

        pair_to_seqs.pop(pair, None)
        for p in dirty_pairs:
            p_cnt = pair_counts.get(p, 0)
            if p_cnt >= min_frequency and _is_valid_pair(p[0], p[1]):
                heapq.heappush(heap, (-p_cnt, p[0], p[1]))

    return vocab, id2tok, stage2_merges


class UnifiedTokenizer:
    """Unified lossless tokenizer supporting byte, BPE, SuperBPE, and Operator-Atomic SuperBPE."""

    pad_token_id: int = PAD_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    pad_id: int = PAD_TOKEN_ID
    bos_id: int = BOS_TOKEN_ID
    eos_id: int = EOS_TOKEN_ID

    def __init__(
        self,
        mode: str = "byte",
        vocab_size: int | None = None,
        *,
        stage1_ratio: float = 0.8,
        min_frequency: int = 2,
        max_superword_len: int = 32,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid tokenizer mode {mode!r}; expected one of {VALID_MODES}")
        if not (0.0 < stage1_ratio <= 1.0):
            raise ValueError(f"stage1_ratio must be in (0, 1], got {stage1_ratio}")
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")
        if max_superword_len < 2:
            raise ValueError(f"max_superword_len must be >= 2, got {max_superword_len}")

        self.mode: str = mode
        self.stage1_ratio: float = float(stage1_ratio)
        self.min_frequency: int = int(min_frequency)
        self.max_superword_len: int = int(max_superword_len)
        self.bytes_per_id: int | None = None

        default_v = 259 if mode == "byte" else 2048
        req_v = default_v if vocab_size is None else int(vocab_size)
        min_req = 259 + len(MULTI_CHAR_ATOMICS) if mode == "superbpe_op_atomic" else 259
        if req_v < min_req:
            raise ValueError(
                f"vocab_size must be >= {min_req} for mode={mode!r}, got {req_v}"
            )
        self._requested_vocab_size: int = req_v
        self.stage1_vocab_size: int = 259

        self._byte_pre = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        self._byte_decoder = decoders.ByteLevel()

        base_vocab = _build_base_vocab()
        self._vocab: dict[str, int] = dict(base_vocab)
        self._id2tok: list[str] = _build_id2tok(self._vocab)
        self._tok_s1: Tokenizer = _build_byte_level_tokenizer(base_vocab, use_regex=False)
        self._s1_json: dict[str, Any] = json.loads(self._tok_s1.to_str())
        self._stage2_merges: list[tuple[str, str]] = []
        self._id_pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        self._nl_containing_ids: frozenset[int] = frozenset({int(self._vocab["Ċ"])})
        self.atomic_token_ids: dict[str, int] = {}
        self._trained: bool = mode == "byte"

        if mode == "superbpe_op_atomic":
            self._insert_atomic_tokens()

        self.newline_token_id: int = int(self._vocab["Ċ"])

    @property
    def vocab_size(self) -> int:
        return len(self._id2tok)

    def _insert_atomic_tokens(self) -> None:
        for atom in MULTI_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            if bl_atom not in self._vocab:
                idx = len(self._vocab)
                self._vocab[bl_atom] = idx
                self._id2tok.append(bl_atom)
        atomic_map: dict[str, int] = {}
        for atom in MULTI_CHAR_ATOMICS + SINGLE_CHAR_ATOMICS:
            bl_atom = self._byte_pre.pre_tokenize_str(atom)[0][0]
            atomic_map[atom] = int(self._vocab[bl_atom])
        self.atomic_token_ids = atomic_map

    def _rebuild_stage2_lookup(self) -> None:
        rank_map: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (a_s, b_s) in enumerate(self._stage2_merges):
            id_a = self._vocab.get(a_s)
            id_b = self._vocab.get(b_s)
            id_ab = self._vocab.get(a_s + b_s)
            if id_a is not None and id_b is not None and id_ab is not None:
                rank_map[(int(id_a), int(id_b))] = (rank, int(id_ab))
        self._id_pair_rank = rank_map
        self._nl_containing_ids = frozenset(
            idx for idx, tok in enumerate(self._id2tok) if "Ċ" in tok
        )

    @classmethod
    def from_corpus(
        cls,
        corpus: Iterable[str] | dict[str, str],
        mode: str = "bpe",
        vocab_size: int = 2048,
        *,
        stage1_ratio: float = 0.8,
        min_frequency: int = 2,
        max_superword_len: int = 32,
    ) -> UnifiedTokenizer:
        tok = cls(
            mode=mode,
            vocab_size=vocab_size,
            stage1_ratio=stage1_ratio,
            min_frequency=min_frequency,
            max_superword_len=max_superword_len,
        )
        tok.train(corpus, vocab_size=vocab_size)
        return tok

    def train(
        self,
        corpus: Iterable[str] | dict[str, str],
        vocab_size: int | None = None,
    ) -> UnifiedTokenizer:
        texts = _normalize_corpus(corpus)
        target_v = self._requested_vocab_size if vocab_size is None else int(vocab_size)
        min_req = 259 + len(MULTI_CHAR_ATOMICS) if self.mode == "superbpe_op_atomic" else 259
        if target_v < min_req:
            raise ValueError(
                f"vocab_size must be >= {min_req} for mode={self.mode!r}, got {target_v}"
            )
        self._requested_vocab_size = target_v

        if self.mode == "byte":
            base_vocab = _build_base_vocab()
            self._vocab = dict(base_vocab)
            self._id2tok = _build_id2tok(self._vocab)
            self._tok_s1 = _build_byte_level_tokenizer(base_vocab, use_regex=False)
            self._s1_json = json.loads(self._tok_s1.to_str())
            self._stage2_merges = []
            self._id_pair_rank = {}
            self.atomic_token_ids = {}
            self.stage1_vocab_size = 259
            self.newline_token_id = int(self._vocab["Ċ"])
            self._rebuild_stage2_lookup()
            self._trained = True
            return self

        if self.mode == "bpe":
            tok_bpe, s1_data = _train_stage1_bpe(
                texts, vocab_size=target_v, min_frequency=self.min_frequency
            )
            self._tok_s1 = tok_bpe
            self._s1_json = s1_data
            self._vocab = {str(k): int(v) for k, v in s1_data["model"]["vocab"].items()}
            self._id2tok = _build_id2tok(self._vocab)
            self._stage2_merges = []
            self._id_pair_rank = {}
            self.atomic_token_ids = {}
            self.stage1_vocab_size = len(self._vocab)
            self.newline_token_id = int(self._vocab["Ċ"])
            self._rebuild_stage2_lookup()
            self._trained = True
            return self

        if self.mode == "superbpe":
            s1_target = max(259, min(target_v, int(round(target_v * self.stage1_ratio))))
            line_counts: Counter[str] = Counter()
            for t in texts:
                for ln in t.splitlines(keepends=True):
                    if ln:
                        line_counts[ln] += 1
            tok_s1, s1_data = _train_stage1_bpe(
                texts, vocab_size=s1_target, min_frequency=self.min_frequency
            )
            vocab = {str(k): int(v) for k, v in s1_data["model"]["vocab"].items()}
            vocab, id2tok, s2_merges = _run_stage2_merges(
                tok_s1=tok_s1,
                text_counts=line_counts,
                vocab=vocab,
                target_vocab_size=target_v,
                min_frequency=self.min_frequency,
                max_superword_len=self.max_superword_len,
            )
            self._tok_s1 = tok_s1
            self._s1_json = s1_data
            self._vocab = vocab
            self._id2tok = id2tok
            self._stage2_merges = s2_merges
            self.stage1_vocab_size = len(s1_data["model"]["vocab"])
            self.atomic_token_ids = {}
            self.newline_token_id = int(self._vocab["Ċ"])
            self._rebuild_stage2_lookup()
            self._trained = True
            return self

        # mode == "superbpe_op_atomic"
        bpe_budget = target_v - len(MULTI_CHAR_ATOMICS)
        s1_target = max(259, min(bpe_budget, int(round(bpe_budget * self.stage1_ratio))))
        span_counts: Counter[str] = Counter()
        s1_spans: list[str] = []
        for t in texts:
            for sp in ATOMIC_RE.split(t):
                if sp:
                    span_counts[sp] += 1
                    s1_spans.append(sp)
        if not s1_spans:
            s1_spans = [" "]
            span_counts[" "] = 1

        tok_s1, s1_data = _train_stage1_bpe(
            s1_spans, vocab_size=s1_target, min_frequency=self.min_frequency
        )
        vocab = {str(k): int(v) for k, v in s1_data["model"]["vocab"].items()}
        vocab, id2tok, s2_merges = _run_stage2_merges(
            tok_s1=tok_s1,
            text_counts=span_counts,
            vocab=vocab,
            target_vocab_size=bpe_budget,
            min_frequency=self.min_frequency,
            max_superword_len=self.max_superword_len,
        )
        self._tok_s1 = tok_s1
        self._s1_json = s1_data
        self._vocab = vocab
        self._id2tok = id2tok
        self._stage2_merges = s2_merges
        self.stage1_vocab_size = len(s1_data["model"]["vocab"])
        self._insert_atomic_tokens()
        self.newline_token_id = int(self._vocab["Ċ"])
        self._rebuild_stage2_lookup()
        self._trained = True
        return self

    def _apply_stage2_merges(self, ids: list[int]) -> list[int]:
        if len(ids) < 2 or not self._id_pair_rank:
            return ids
        cur = list(ids)
        pair_rank = self._id_pair_rank
        while len(cur) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            best_merged = -1
            for i in range(len(cur) - 1):
                entry = pair_rank.get((cur[i], cur[i + 1]))
                if entry is not None:
                    rank, merged_id = entry
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = (cur[i], cur[i + 1])
                        best_merged = merged_id
            if best_pair is None:
                break
            a, b = best_pair
            nxt: list[int] = []
            i = 0
            n = len(cur)
            while i < n:
                if i + 1 < n and cur[i] == a and cur[i + 1] == b:
                    nxt.append(best_merged)
                    i += 2
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        if not text:
            out: list[int] = []
            if add_bos:
                out.append(self.bos_token_id)
            if add_eos:
                out.append(self.eos_token_id)
            return out

        if self.mode in ("byte", "bpe"):
            ids = list(self._tok_s1.encode(text, add_special_tokens=False).ids)
        elif self.mode == "superbpe":
            s1_ids = self._tok_s1.encode(text, add_special_tokens=False).ids
            ids = []
            seg: list[int] = []
            nl_set = self._nl_containing_ids
            for tid in s1_ids:
                if tid in nl_set:
                    if seg:
                        ids.extend(self._apply_stage2_merges(seg))
                        seg = []
                    ids.append(int(tid))
                else:
                    seg.append(int(tid))
            if seg:
                ids.extend(self._apply_stage2_merges(seg))
        else:
            # superbpe_op_atomic
            segments: list[tuple[bool, Any]] = []
            gaps: list[str] = []
            pos = 0
            for match in ATOMIC_RE.finditer(text):
                start, end = match.span()
                if start > pos:
                    gap_idx = len(gaps)
                    gaps.append(text[pos:start])
                    segments.append((False, gap_idx))
                segments.append((True, self.atomic_token_ids[match.group(0)]))
                pos = end
            if pos < len(text):
                gap_idx = len(gaps)
                gaps.append(text[pos:])
                segments.append((False, gap_idx))

            encoded_gaps: list[list[int]] = []
            if gaps:
                batch_out = self._tok_s1.encode_batch(gaps, add_special_tokens=False)
                encoded_gaps = [self._apply_stage2_merges(enc.ids) for enc in batch_out]

            ids = []
            for is_atom, val in segments:
                if is_atom:
                    ids.append(int(val))
                else:
                    ids.extend(encoded_gaps[val])

        if add_bos:
            ids = [self.bos_token_id] + ids
        if add_eos:
            ids = ids + [self.eos_token_id]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if not ids:
            return ""
        vsize = len(self._id2tok)
        clean_ids: list[int] = []
        for raw_id in ids:
            tid = int(raw_id)
            if tid < 0 or tid >= vsize:
                continue
            if skip_special_tokens and tid in _SPECIAL_ID_SET:
                continue
            clean_ids.append(tid)

        if not clean_ids:
            return ""

        if skip_special_tokens or not any(tid in _SPECIAL_ID_SET for tid in clean_ids):
            return self._byte_decoder.decode([self._id2tok[tid] for tid in clean_ids])

        parts: list[str] = []
        buf: list[str] = []
        for tid in clean_ids:
            if tid in _SPECIAL_ID_SET:
                if buf:
                    parts.append(self._byte_decoder.decode(buf))
                    buf.clear()
                parts.append(self._id2tok[tid])
            else:
                buf.append(self._id2tok[tid])
        if buf:
            parts.append(self._byte_decoder.decode(buf))
        return "".join(parts)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        is_json_file = out_path.suffix.lower() == ".json"
        if is_json_file:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            json_path = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            json_path = out_path / "tokenizer.json"

        payload: dict[str, Any] = {
            "format_version": _TOKENIZER_FORMAT_VERSION,
            "mode": self.mode,
            "vocab_size": self.vocab_size,
            "requested_vocab_size": self._requested_vocab_size,
            "stage1_vocab_size": self.stage1_vocab_size,
            "stage1_ratio": self.stage1_ratio,
            "min_frequency": self.min_frequency,
            "max_superword_len": self.max_superword_len,
            "special_tokens": list(SPECIAL_TOKENS),
            "pad_token_id": self.pad_token_id,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "newline_token_id": self.newline_token_id,
            "vocab": self._vocab,
            "stage2_merges": [list(m) for m in self._stage2_merges],
            "stage1_tokenizer": self._s1_json,
            "atomic_token_ids": self.atomic_token_ids,
        }
        _assert_privacy_clean(payload)

        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

        if not is_json_file:
            cfg = {
                "format_version": _TOKENIZER_FORMAT_VERSION,
                "mode": self.mode,
                "vocab_size": self.vocab_size,
                "requested_vocab_size": self._requested_vocab_size,
                "stage1_vocab_size": self.stage1_vocab_size,
                "stage1_ratio": self.stage1_ratio,
                "min_frequency": self.min_frequency,
                "max_superword_len": self.max_superword_len,
                "pad_token_id": self.pad_token_id,
                "bos_token_id": self.bos_token_id,
                "eos_token_id": self.eos_token_id,
                "newline_token_id": self.newline_token_id,
            }
            _assert_privacy_clean(cfg)
            with open(out_path / "tokenizer_config.json", "w", encoding="utf-8") as fh:
                json.dump(cfg, fh, indent=2, sort_keys=True)

        return out_path

    @classmethod
    def load(cls, path: str | Path) -> UnifiedTokenizer:
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tokenizer path does not exist: {in_path}")
        json_path = in_path / "tokenizer.json" if in_path.is_dir() else in_path
        if not json_path.is_file():
            raise FileNotFoundError(f"Tokenizer JSON file not found: {json_path}")

        with open(json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        if payload.get("format_version") != _TOKENIZER_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported tokenizer format_version: {payload.get('format_version')!r}"
            )

        tok = cls(
            mode=str(payload["mode"]),
            vocab_size=int(payload.get("requested_vocab_size", payload["vocab_size"])),
            stage1_ratio=float(payload.get("stage1_ratio", 0.8)),
            min_frequency=int(payload.get("min_frequency", 2)),
            max_superword_len=int(payload.get("max_superword_len", 32)),
        )
        tok._s1_json = dict(payload["stage1_tokenizer"])
        tok._tok_s1 = Tokenizer.from_str(json.dumps(tok._s1_json))
        tok._vocab = {str(k): int(v) for k, v in payload["vocab"].items()}
        tok._id2tok = _build_id2tok(tok._vocab)
        tok._stage2_merges = [(str(a), str(b)) for a, b in payload.get("stage2_merges", [])]
        tok.stage1_vocab_size = int(payload.get("stage1_vocab_size", tok.stage1_vocab_size))
        tok.newline_token_id = int(payload.get("newline_token_id", tok._vocab["Ċ"]))
        tok.atomic_token_ids = {
            str(k): int(v) for k, v in payload.get("atomic_token_ids", {}).items()
        }
        if tok.mode == "superbpe_op_atomic" and not tok.atomic_token_ids:
            tok._insert_atomic_tokens()
        tok._rebuild_stage2_lookup()
        tok._trained = True
        return tok
