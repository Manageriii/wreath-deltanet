"""Unified 3:1 Hybrid Wreath-DeltaNet Language Model (wreath_v12)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wreath_v12.quantization import cast_precision
from wreath_v12.wreath_layer import SwiGLU, WreathConfig, WreathLinearLayer

_UNSET: Any = object()


def apply_rope(
    x: torch.Tensor, base: float = 10000.0, scale: float = 1.0
) -> torch.Tensor:
    """Applies Rotary Position Embedding to `[B, H, T, d_head]` (CPU & MPS safe)."""
    _, _, T, D = x.shape
    half = D // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    pos = torch.arange(T, device=x.device, dtype=torch.float32) / float(scale)
    angles = torch.outer(pos, inv_freq).view(1, 1, T, half)
    c, s = torch.cos(angles).to(x.dtype), torch.sin(angles).to(x.dtype)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).reshape_as(x)


def _alibi_slopes(n_heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    exps = torch.arange(1, n_heads + 1, device=device, dtype=torch.float32)
    slopes = torch.pow(2.0, -8.0 * exps / float(n_heads))
    return slopes.to(dtype).view(1, n_heads, 1, 1)


class HybridFullAttentionLayer(nn.Module):
    """Top full-attention block supporting RoPE, NoPE, ALiBi, scaled RoPE, and sliding window."""

    def __init__(self, config: WreathConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads

        self.norm1 = nn.RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.norm2 = nn.RMSNorm(self.d_model)
        self.mlp = SwiGLU(self.d_model, mult=config.mlp_mult)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        precision_override: str | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        cfg = self.config
        eff_prec = cfg.precision if precision_override is None else str(precision_override)
        if eff_prec not in ("fp32", "bf16", "fp8_sim"):
            raise ValueError(f"Invalid precision override: {eff_prec!r}")
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        if cfg.pos_encoding == "rope":
            q = apply_rope(q, base=cfg.rope_base, scale=1.0)
            k = apply_rope(k, base=cfg.rope_base, scale=1.0)
        elif cfg.pos_encoding in ("rope_scaled", "rope_sliding"):
            q = apply_rope(q, base=cfg.rope_base, scale=cfg.rope_scale)
            k = apply_rope(k, base=cfg.rope_base, scale=cfg.rope_scale)
        elif cfg.pos_encoding in ("nope", "alibi"):
            pass
        else:
            raise ValueError(f"Unknown pos_encoding: {cfg.pos_encoding!r}")

        if eff_prec != "fp32":
            q = cast_precision(q, eff_prec, use_ste=self.training)
            k = cast_precision(k, eff_prec, use_ste=self.training)
            v = cast_precision(v, eff_prec, use_ste=self.training)

        window = cfg.attn_window
        if cfg.pos_encoding == "rope_sliding" and window is None:
            window = 32

        need_explicit_mask = (
            attention_mask is not None
            or window is not None
            or cfg.pos_encoding == "alibi"
        )

        if not need_explicit_mask:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            idx = torch.arange(T, device=x.device)
            diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T], i - j
            allowed = diff >= 0
            if window is not None:
                allowed = allowed & (diff < int(window))
            allowed = allowed.view(1, 1, T, T).expand(B, 1, T, T)

            if attention_mask is not None:
                key_valid = attention_mask.bool().view(B, 1, 1, T)
                allowed = allowed & key_valid
                # Prevent all-masked rows (e.g. leading pad) from producing NaN
                eye = torch.eye(T, device=x.device, dtype=torch.bool).view(1, 1, T, T)
                no_valid = ~allowed.any(dim=-1, keepdim=True)
                allowed = torch.where(no_valid, eye, allowed)

            if cfg.pos_encoding == "alibi":
                slopes = _alibi_slopes(self.n_heads, x.device, q.dtype)
                dist = diff.clamp(min=0).to(q.dtype).view(1, 1, T, T)
                bias = -slopes * dist
                neg_inf = torch.full_like(bias, -1e4 if q.dtype == torch.bfloat16 else -1e9)
                attn_mask = torch.where(allowed.expand(B, self.n_heads, T, T), bias, neg_inf)
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=allowed, is_causal=False
                )

        y = y.to(x.dtype).transpose(1, 2).reshape(B, T, D)
        x = x + self.out_proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class Hybrid3to1WreathLM(nn.Module):
    """3:1 Hybrid LM (3 WreathLinearLayer + 1 HybridFullAttentionLayer)."""

    def __init__(self, config: WreathConfig):
        super().__init__()
        self.config = config
        self.emb = nn.Embedding(config.vocab_size, config.d_model)
        if getattr(config, "emb_init_std", None) is not None:
            nn.init.normal_(self.emb.weight, std=float(config.emb_init_std))
        self.pos_emb = (
            nn.Embedding(config.max_pos_emb, config.d_model)
            if config.use_abs_pos_emb
            else None
        )

        self.lin0 = WreathLinearLayer(config, layer_idx=0)
        self.lin1 = WreathLinearLayer(config, layer_idx=1)
        self.lin2 = WreathLinearLayer(config, layer_idx=2)
        self.attn3 = HybridFullAttentionLayer(config)
        self.norm_f = nn.RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.head.weight = self.emb.weight

        if config.enable_probes:
            self.probe_a = nn.Linear(config.d_model, 10)
            self.probe_b = nn.Linear(config.d_model, 10)
            self.probe_c = nn.Linear(config.d_model, 10)
            self.probe_t = nn.Linear(config.d_model, 12)

    def get_gate_stats(self) -> dict[str, list[float]]:
        stats: dict[str, list[float]] = {}
        for idx, layer in enumerate((self.lin0, self.lin1, self.lin2)):
            if layer.n_wreath_heads > 0 and hasattr(layer, "wreath_swap_gate"):
                stats[f"lin{idx}_swap_sigmoid"] = [
                    round(float(torch.sigmoid(v).item()), 4)
                    for v in layer.wreath_swap_gate.detach().cpu()
                ]
                stats[f"lin{idx}_clk_tanh"] = [
                    round(float(torch.tanh(v).item()), 4)
                    for v in layer.wreath_clk_gate.detach().cpu()
                ]
            elif getattr(layer, "use_householder_clk_gear", False):
                stats[f"lin{idx}_clk_gear_cbeta_bias"] = [
                    round(float(torch.sigmoid(layer.c_beta.bias.detach()).item()), 4)
                ]
        return stats

    def forward(
        self,
        input_ids: torch.Tensor,
        tracker_enabled: bool = True,
        snap_chunk: int | None = _UNSET,
        return_probes: bool = False,
        attention_mask: torch.Tensor | None = None,
        train_overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        B, T = input_ids.shape
        cfg = self.config
        effective_snap = cfg.snap_chunk_size if snap_chunk is _UNSET else snap_chunk
        disable_tracker = not tracker_enabled

        x = self.emb(input_ids)
        if self.pos_emb is not None:
            pos = torch.arange(T, device=input_ids.device).unsqueeze(0) % cfg.max_pos_emb
            x = x + self.pos_emb(pos)

        if attention_mask is not None:
            pad_mask = attention_mask.bool()
        elif cfg.reg_mask_pad:
            pad_mask = input_ids != cfg.pad_token_id
        else:
            pad_mask = None

        boundary_mask: torch.Tensor | None = None
        if (
            effective_snap is not None
            and effective_snap > 0
            and cfg.snap_mode == "op_boundary"
            and len(cfg.snap_boundary_token_ids) > 0
        ):
            boundary_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for tid in cfg.snap_boundary_token_ids:
                boundary_mask = boundary_mask | (input_ids == int(tid))

        x, r0 = self.lin0(
            x,
            snap_c=effective_snap,
            disable_tracker=disable_tracker,
            pad_mask=pad_mask,
            boundary_mask=boundary_mask,
            train_overrides=train_overrides,
        )
        x, r1 = self.lin1(
            x,
            snap_c=effective_snap,
            disable_tracker=disable_tracker,
            pad_mask=pad_mask,
            boundary_mask=boundary_mask,
            train_overrides=train_overrides,
        )
        hidden_lin1 = (
            self.norm_f(x)
            if getattr(cfg, "aux_lin1_clk_probe_weight", 0.0) > 0.0
            else None
        )
        x, r2 = self.lin2(
            x,
            snap_c=effective_snap,
            disable_tracker=disable_tracker,
            pad_mask=pad_mask,
            boundary_mask=boundary_mask,
            train_overrides=train_overrides,
        )
        hidden_lin2 = (
            self.norm_f(x)
            if getattr(cfg, "aux_lin2_probe_weight", 0.0) > 0.0
            else None
        )

        prec_ov = train_overrides.get("precision") if train_overrides is not None else None
        x = self.attn3(x, attention_mask=attention_mask, precision_override=prec_ov)
        h = self.norm_f(x)
        logits = self.head(h)

        reg_loss = r0 + r1 + r2
        reg_clk = (
            self.lin0.last_reg_clk.to(logits.device)
            + self.lin1.last_reg_clk.to(logits.device)
            + self.lin2.last_reg_clk.to(logits.device)
        )
        reg_swap = (
            self.lin0.last_reg_swap.to(logits.device)
            + self.lin1.last_reg_swap.to(logits.device)
            + self.lin2.last_reg_swap.to(logits.device)
        )
        reg_cbeta = (
            self.lin0.last_reg_cbeta.to(logits.device)
            + self.lin1.last_reg_cbeta.to(logits.device)
            + self.lin2.last_reg_cbeta.to(logits.device)
        )
        swap_neg_mean = torch.stack(
            [
                self.lin0.last_swap_neg_mean.to(logits.device),
                self.lin1.last_swap_neg_mean.to(logits.device),
                self.lin2.last_swap_neg_mean.to(logits.device),
            ]
        ).max()
        clk_ent = (
            self.lin0.last_clk_ent.to(logits.device)
            + self.lin1.last_clk_ent.to(logits.device)
            + self.lin2.last_clk_ent.to(logits.device)
        )
        clk_prob_err = (
            self.lin0.last_clk_prob_err.to(logits.device)
            + self.lin1.last_clk_prob_err.to(logits.device)
            + self.lin2.last_clk_prob_err.to(logits.device)
        )
        reg_clk_ortho = (
            self.lin0.last_clk_ortho.to(logits.device)
            + self.lin1.last_clk_ortho.to(logits.device)
            + self.lin2.last_clk_ortho.to(logits.device)
        )
        reg_clk_o12 = (
            self.lin0.last_clk_o12.to(logits.device)
            + self.lin1.last_clk_o12.to(logits.device)
            + self.lin2.last_clk_o12.to(logits.device)
        )

        probes = None
        if return_probes and cfg.enable_probes:
            probes = {
                "a": self.probe_a(h),
                "b": self.probe_b(h),
                "c": self.probe_c(h),
                "t": self.probe_t(h),
            }

        return {
            "logits": logits,
            "reg_loss": reg_loss,
            "reg_clk": reg_clk,
            "reg_clk_ortho": reg_clk_ortho,
            "reg_clk_o12": reg_clk_o12,
            "reg_swap": reg_swap,
            "reg_cbeta": reg_cbeta,
            "swap_neg_mean": swap_neg_mean,
            "clk_ent": clk_ent,
            "clk_prob_err": clk_prob_err,
            "hidden": h,
            "hidden_lin1": hidden_lin1,
            "hidden_lin2": hidden_lin2,
            "gate_stats": self.get_gate_stats(),
            "probes": probes,
        }

    def _probe_ce_on_vecs(
        self,
        hs: torch.Tensor,
        states: list[tuple[int, int, int, int]],
        components: tuple[str, ...] = ("a", "b", "c", "t"),
    ) -> torch.Tensor:
        losses = []
        if "a" in components:
            ta = torch.tensor([s[0] for s in states], dtype=torch.long, device=hs.device)
            losses.append(F.cross_entropy(self.probe_a(hs), ta))
        if "b" in components:
            tb = torch.tensor([s[1] for s in states], dtype=torch.long, device=hs.device)
            losses.append(F.cross_entropy(self.probe_b(hs), tb))
        if "c" in components:
            tc = torch.tensor([s[2] for s in states], dtype=torch.long, device=hs.device)
            losses.append(F.cross_entropy(self.probe_c(hs), tc))
        if "t" in components:
            tt = torch.tensor([s[3] for s in states], dtype=torch.long, device=hs.device)
            losses.append(F.cross_entropy(self.probe_t(hs), tt))
        if not losses:
            raise ValueError("components must include at least one of 'a', 'b', 'c', 't'")
        return sum(losses) / float(len(losses))

    def state_probe_loss(
        self,
        hidden: torch.Tensor,
        items_or_positions: list[dict] | list[int],
        states: list[tuple[int, int, int, int]] | None = None,
        components: tuple[str, ...] = ("a", "b", "c", "t"),
    ) -> torch.Tensor:
        """Computes state probe CE either for a single `[T, D]` item or a batch of items."""
        if not self.config.enable_probes:
            raise RuntimeError("state_probe_loss called with enable_probes=False")

        # Single-item call matching exp9d: state_probe_loss(h[b], positions, states)
        if states is not None:
            pos_t = torch.tensor(items_or_positions, dtype=torch.long, device=hidden.device)
            return self._probe_ce_on_vecs(hidden[pos_t], states, components=components)

        # Batched call: hidden [B, T, D], items_or_positions: list[dict]
        items = items_or_positions
        mode = self.config.probe_loss_balancing
        if mode == "per_item":
            losses = []
            for b, it in enumerate(items):
                pos_t = torch.tensor(it["trace_pos"], dtype=torch.long, device=hidden.device)
                losses.append(
                    self._probe_ce_on_vecs(
                        hidden[b, pos_t], it["trace_states"], components=components
                    )
                )
            return torch.stack(losses).mean()

        if mode == "per_op_token":
            vecs = []
            all_states: list[tuple[int, int, int, int]] = []
            for b, it in enumerate(items):
                pos_t = torch.tensor(it["trace_pos"], dtype=torch.long, device=hidden.device)
                vecs.append(hidden[b, pos_t])
                all_states.extend(it["trace_states"])
            return self._probe_ce_on_vecs(
                torch.cat(vecs, dim=0), all_states, components=components
            )

        if mode == "final_weighted":
            inter_vecs = []
            inter_states: list[tuple[int, int, int, int]] = []
            final_vecs = []
            final_states: list[tuple[int, int, int, int]] = []
            for b, it in enumerate(items):
                tp = it["trace_pos"]
                ts = it["trace_states"]
                final_vecs.append(hidden[b, tp[-1]])
                final_states.append(ts[-1])
                if len(tp) > 1:
                    pos_t = torch.tensor(tp[:-1], dtype=torch.long, device=hidden.device)
                    inter_vecs.append(hidden[b, pos_t])
                    inter_states.extend(ts[:-1])
            final_loss = self._probe_ce_on_vecs(
                torch.stack(final_vecs, dim=0), final_states, components=components
            )
            if inter_vecs:
                inter_loss = self._probe_ce_on_vecs(
                    torch.cat(inter_vecs, dim=0), inter_states, components=components
                )
                return 0.5 * final_loss + 0.5 * inter_loss
            return final_loss

        raise ValueError(f"Unknown probe_loss_balancing: {mode!r}")

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor | list[list[int]],
        max_new_tokens: int,
        eos_token_id: int | None = None,
        tracker_enabled: bool = True,
        snap_chunk: int | None = _UNSET,
        pad_token_id: int | None = None,
    ) -> torch.Tensor:
        """Strictly greedy autoregressive generation with exact batched == unbatched parity.

        Returns generated token IDs of shape `[B, max_new_tokens]` (or `[max_new_tokens]`
        if `prompt_ids` was a 1D tensor), right-padded with `pad_token_id` after `eos_token_id`.
        """
        was_training = self.training
        self.eval()
        device = self.emb.weight.device
        pad_id = self.config.pad_token_id if pad_token_id is None else int(pad_token_id)

        def _strip_trailing_pad(seq: list[int]) -> list[int]:
            end = len(seq)
            while end > 1 and seq[end - 1] == pad_id:
                end -= 1
            return seq[:end]

        squeeze_1d = False
        if isinstance(prompt_ids, torch.Tensor):
            if prompt_ids.dim() == 1:
                squeeze_1d = True
                prompts = [_strip_trailing_pad(prompt_ids.tolist())]
            elif prompt_ids.dim() == 2:
                prompts = [_strip_trailing_pad(row) for row in prompt_ids.tolist()]
            else:
                raise ValueError(f"Expected 1D or 2D prompt_ids, got shape {prompt_ids.shape}")
        else:
            prompts = [_strip_trailing_pad(list(p)) for p in prompt_ids]

        B = len(prompts)
        if B == 0:
            if was_training:
                self.train()
            return torch.empty((0, max_new_tokens), dtype=torch.long, device=device)

        lengths = [len(p) for p in prompts]
        if any(length == 0 for length in lengths):
            if was_training:
                self.train()
            raise ValueError("generate_greedy requires non-empty prompts (length >= 1)")
        max_p = max(lengths)
        buf = torch.full((B, max_p + max_new_tokens), pad_id, dtype=torch.long, device=device)
        for b, p in enumerate(prompts):
            buf[b, : len(p)] = torch.tensor(p, dtype=torch.long, device=device)

        out_buf = torch.full((B, max_new_tokens), pad_id, dtype=torch.long, device=device)
        cur_lens = list(lengths)
        done = [False] * B

        for step in range(max_new_tokens):
            if all(done):
                break
            cur_max = max(cur_lens)
            out = self.forward(
                buf[:, :cur_max],
                tracker_enabled=tracker_enabled,
                snap_chunk=snap_chunk,
            )
            pos_idx = torch.tensor([cl - 1 for cl in cur_lens], dtype=torch.long, device=device)
            next_toks = out["logits"][torch.arange(B, device=device), pos_idx].argmax(dim=-1).tolist()
            for b in range(B):
                if done[b]:
                    continue
                tok = int(next_toks[b])
                out_buf[b, step] = tok
                if eos_token_id is not None and tok == int(eos_token_id):
                    done[b] = True
                else:
                    buf[b, cur_lens[b]] = tok
                    cur_lens[b] += 1

        if was_training:
            self.train()
        return out_buf[0] if squeeze_1d else out_buf
