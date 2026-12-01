#!/usr/bin/env python3
"""Generate publication-grade vector SVG figures for Dual-Gear Wreath-DeltaNet (v1.1 + v1.2).

Zero external dependencies (pure Python 3 stdlib).
Outputs crisp white-card SVGs (readable on both GitHub Light & Dark themes and
directly embeddable into PDF/LaTeX reports):
  - figures/fig1_horizon_scaling_bf16_fp8.svg
  - figures/fig2_mps_chunk_goldilocks.svg
  - figures/fig3_crt_clock_and_hybrid_lm.svg
  - figures/fig4_v12_long_horizon_multiseed.svg
  - figures/fig5_v12_unified_tokenizer_pareto.svg
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif;">\n'
        f'  <rect x="1" y="1" width="{w-2}" height="{h-2}" rx="14" fill="#ffffff" stroke="#e2e8f0" stroke-width="2"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def draw_line_panel(
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    title: str,
    subtitle: str,
    x_labels: list[str],
    series: list[dict],
    y_label: str = "Accuracy (%)",
    x_label: str = "Sequence Length L (log scale)",
    legend_col2_offset: float = 238.0,
) -> str:
    max_y = 106.0  # slight headroom so 100% markers sit cleanly inside top border
    parts = [
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 - 34:.1f}" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">{esc(title)}</text>',
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 - 15:.1f}" text-anchor="middle" font-size="11" fill="#475569">{esc(subtitle)}</text>',
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]

    # Y gridlines 0..100
    for yv in (0, 20, 40, 60, 80, 100):
        yy = y0 + ph - (yv / max_y) * ph
        parts.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')

    # X ticks with slight horizontal padding inside plot box so edge dots stay crisp
    pad_x = 16.0
    n = len(x_labels)
    xs = [x0 + pad_x + (i / max(1, n - 1)) * (pw - 2 * pad_x) for i in range(n)]
    for xi, lbl in zip(xs, x_labels):
        parts.append(f'  <line x1="{xi:.1f}" y1="{y0}" x2="{xi:.1f}" y2="{y0+ph}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xi:.1f}" y="{y0 + ph + 18:.1f}" text-anchor="middle" font-size="11" fill="#334155">{esc(lbl)}</text>')

    parts.append(
        f'  <text x="{x0 - 46:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {x0 - 46:.1f} {y0 + ph/2:.1f})">{esc(y_label)}</text>'
    )
    parts.append(
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 + ph + 39:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{esc(x_label)}</text>'
    )

    # Lines & points
    for s in series:
        pts = []
        valid_pts = []
        for xi, val in zip(xs, s["values"]):
            if val is None:
                continue
            yy = y0 + ph - (val / max_y) * ph
            pts.append(f"{xi:.1f},{yy:.1f}")
            valid_pts.append((xi, yy, val))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        sw = s.get("width", 2.6)
        parts.append(
            f'  <polyline fill="none" stroke="{s["color"]}" stroke-width="{sw}"{dash} points="{" ".join(pts)}"/>'
        )
        for xi, yy, _ in valid_pts:
            r = 4.2 if sw >= 3.0 else 3.4
            parts.append(f'  <circle cx="{xi:.1f}" cy="{yy:.1f}" r="{r}" fill="{s["color"]}" stroke="#ffffff" stroke-width="1.2"/>')

    # Legend below panel (explicit wide two-column separation so labels never touch)
    ly = y0 + ph + 62
    lx = x0
    for idx, s in enumerate(series):
        col = idx % 2
        row = idx // 2
        cx = lx + col * legend_col2_offset
        cy = ly + row * 21
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+18:.1f}" y2="{cy:.1f}" stroke="{s["color"]}" stroke-width="3"{dash}/>')
        parts.append(f'  <text x="{cx+24:.1f}" y="{cy+4:.1f}" font-size="10.8" fill="#1e293b">{esc(s["label"])}</text>')

    return "\n".join(parts)


def make_fig1():
    w, h = 1120, 495
    p1 = draw_line_panel(
        x0=76,
        y0=102,
        pw=452,
        ph=250,
        title="(A) Low-Precision Horizon Collapse vs. Chunk Snap (S5)",
        subtitle="Exact Householder generators in dense rotated basis (exp5)",
        x_labels=["64", "256", "1,024", "4,096", "16,384"],
        series=[
            {"label": "BF16 C=64 & FP8 C=4 (Ours)", "values": [100.0, 100.0, 100.0, 100.0, 100.0], "color": "#059669", "width": 3.5},
            {"label": "BF16 RTN (DeltaProduct-style)", "values": [100.0, 100.0, 100.0, 96.1, 0.8], "color": "#2563eb", "dash": "6,4"},
            {"label": "FP8 Stoch. Round + Stiefel", "values": [100.0, 100.0, 100.0, 32.0, 2.3], "color": "#d97706", "dash": "4,3"},
            {"label": "FP8 Chunk C=256 (Too Wide)", "values": [100.0, 89.8, 70.3, 22.7, 0.0], "color": "#9333ea", "dash": "2,3"},
            {"label": "FP8 RTN Unsnapped", "values": [100.0, 89.8, 1.6, 0.0, 0.0], "color": "#dc2626"},
        ],
        legend_col2_offset=234.0,
    )
    p2 = draw_line_panel(
        x0=618,
        y0=102,
        pw=452,
        ph=250,
        title="(B) Zero-Shot 682x Extrapolation (Trained ONLY at L=48)",
        subtitle="80% distractor chatter (~26,200 fillers at L=32,768; exp1 & exp2)",
        x_labels=["48 (1x)", "2,048 (42x)", "8,192 (170x)", "32,768 (682x)"],
        series=[
            {"label": "Adaptive Magnet + Dead-Zone (Ours)", "values": [100.0, 99.4, 100.0, 100.0], "color": "#059669", "width": 3.5},
            {"label": "Adaptive Magnet + Leaky Gate", "values": [100.0, 100.0, 100.0, 99.4], "color": "#0284c7", "dash": "5,3"},
            {"label": "Baseline Gated DeltaNet (No Wreath)", "values": [63.7, 60.0, 62.5, None], "color": "#64748b", "dash": "4,4"},
            {"label": "Smooth Wreath-GDN (No Magnet)", "values": [100.0, 18.1, 10.6, 14.4], "color": "#dc2626"},
        ],
        legend_col2_offset=254.0,
    )
    header = f'  <text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="18.5" font-weight="800" fill="#0f172a">Figure 1: Breaking the BF16 &amp; FP8 Precision-Horizon Trilemma</text>'
    svg = svg_wrap(w, h, header + "\n" + p1 + "\n" + p2)
    (FIG_DIR / "fig1_horizon_scaling_bf16_fp8.svg").write_text(svg, encoding="utf-8")


def make_fig2():
    # Apple Silicon MPS Goldilocks curve (bench_gpu_chunks.py, L=8,192)
    w, h = 960, 455
    x0, y0, pw, ph = 94, 102, 764, 240
    cats = [
        "Sequential\n(Loop)",
        "Chunk C=8\n(1024 chunks)",
        "Chunk C=64\n(OURS: Sweet Spot)",
        "Chunk C=512\n(16 chunks)",
        "Unsnapped\n(C=8,192)",
    ]
    ms_vals = [2951.0, 1063.0, 471.0, 1964.0, 916.0]
    acc_vals = [100.0, 100.0, 100.0, 100.0, 42.5]

    parts = [
        f'  <text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="18" font-weight="800" fill="#0f172a">Figure 2: Apple Silicon (M4 Pro MPS) Chunk-Size Goldilocks Curve (L = 8,192)</text>',
        f'  <text x="{w/2:.1f}" y="58" text-anchor="middle" font-size="12" fill="#475569">Tournament-bracket chunk scan achieves 6.3x wall-clock speedup at C=64 while preserving 100.0% BF16 accuracy</text>',
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]

    # Left Y axis: ms (0..4000) keeps 2951 ms bar well below the 100% accuracy line
    max_ms = 4000.0
    for mv in (0, 1000, 2000, 3000, 4000):
        yy = y0 + ph - (mv / max_ms) * ph
        parts.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{x0-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#1d4ed8">{mv} ms</text>')

    # Right Y axis: Acc (0..100%) aligned with gridlines and matched to red curve color
    for av in (0, 25, 50, 75, 100):
        yy = y0 + ph - (av / 100.0) * ph
        parts.append(f'  <text x="{x0+pw+10}" y="{yy+4:.1f}" text-anchor="start" font-size="11" fill="#b91c1c">{av}%</text>')

    parts.append(
        f'  <text x="24" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="700" '
        f'fill="#1d4ed8" transform="rotate(-90 24 {y0+ph/2:.1f})">GPU Wall-Clock Latency (ms, lower is better)</text>'
    )
    parts.append(
        f'  <text x="{w-24}" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="700" '
        f'fill="#b91c1c" transform="rotate(90 {w-24} {y0+ph/2:.1f})">BF16 State Accuracy (%)</text>'
    )

    step_w = pw / len(cats)
    bar_w = step_w * 0.46
    acc_pts = []
    for i, (cat, ms, acc) in enumerate(zip(cats, ms_vals, acc_vals)):
        cx = x0 + (i + 0.5) * step_w
        bh = (ms / max_ms) * ph
        by = y0 + ph - bh
        is_best = i == 2
        fill = "#059669" if is_best else ("#94a3b8" if i == 0 else "#3b82f6")
        parts.append(f'  <rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="6" fill="{fill}" opacity="0.88"/>')
        lbl_top = f"{int(ms)} ms (6.3x!)" if is_best else f"{int(ms)} ms"
        parts.append(f'  <text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{lbl_top}</text>')
        for li, line in enumerate(cat.split("\n")):
            fw = "700" if is_best else "500"
            parts.append(f'  <text x="{cx:.1f}" y="{y0 + ph + 19 + li*15:.1f}" text-anchor="middle" font-size="11" font-weight="{fw}" fill="#334155">{esc(line)}</text>')
        ay = y0 + ph - (acc / 100.0) * ph
        acc_pts.append((cx, ay, acc))

    parts.append(
        '  <polyline fill="none" stroke="#dc2626" stroke-width="3" stroke-dasharray="6,3" points="'
        + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in acc_pts)
        + '"/>'
    )
    for idx, (x, y, acc) in enumerate(acc_pts):
        parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')
        if idx < 4:
            # Place 100.0% and 96.0% cleanly ABOVE the red curve (well inside headroom above plot box)
            parts.append(
                f'  <text x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#b91c1c">{acc:.1f}%</text>'
            )
        else:
            # Place 42.5% cleanly to the RIGHT of the dot, clear of both the incoming diagonal and the 916 ms bar
            parts.append(
                f'  <text x="{x + 11:.1f}" y="{y + 4:.1f}" text-anchor="start" font-size="11" font-weight="700" fill="#b91c1c">{acc:.1f}%</text>'
            )

    # Legend centered at bottom
    parts.append(f'  <rect x="215" y="{h-36}" width="14" height="14" rx="3" fill="#059669"/>')
    parts.append(f'  <text x="235" y="{h-25}" font-size="11.5" fill="#1e293b">Optimal Chunk C=64 (471 ms, 6.3x speedup, 100% acc)</text>')
    parts.append(f'  <line x1="575" y1="{h-29}" x2="599" y2="{h-29}" stroke="#dc2626" stroke-width="3" stroke-dasharray="6,3"/>')
    parts.append(f'  <text x="605" y="{h-25}" font-size="11.5" fill="#1e293b">BF16 State Accuracy (%)</text>')

    svg = svg_wrap(w, h, "\n".join(parts))
    (FIG_DIR / "fig2_mps_chunk_goldilocks.svg").write_text(svg, encoding="utf-8")


def make_fig3():
    exp7 = json.loads((RES_DIR / "exp7_universal_60tick.json").read_text(encoding="utf-8"))
    exp8 = json.loads((RES_DIR / "exp8_hybrid_text_perplexity.json").read_text(encoding="utf-8"))

    w, h = 1120, 495
    parts = [
        f'  <text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="18" font-weight="800" fill="#0f172a">Figure 3: v1.1 Results — Prime-Power CRT Universal Clocks &amp; 3:1 Hybrid Real Python/English LM</text>'
    ]

    # Left panel: Exp 7 CRT vs Monolithic Z_60 in 8-bit FP8 + End-to-End 0-Reset Extrapolation
    x0, y0, pw, ph = 80, 106, 448, 250
    max_acc = 115.0  # headroom so 100.0% bar labels sit cleanly inside plot box, never touching subtitle
    parts += [
        f'  <text x="{x0+pw/2:.1f}" y="{y0-34:.1f}" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">(A) Universal 60-Tick Clock: Monolithic vs. CRT (Exp 7)</text>',
        f'  <text x="{x0+pw/2:.1f}" y="{y0-15:.1f}" text-anchor="middle" font-size="11" fill="#475569">FP8 Exact (left 2) &amp; End-to-End Zero-Reset at L=16,384 (right 3)</text>',
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]
    for yv in (0, 20, 40, 60, 80, 100):
        yy = y0 + ph - (yv / max_acc) * ph
        parts.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')
    parts.append(
        f'  <text x="{x0-48}" y="{y0+ph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {x0-48} {y0+ph/2:.1f})">Exact mod-60 Accuracy (%)</text>'
    )

    fp8_mono_c4 = exp7["part_7a_margin_sweep"]["fp8"]["C=4"]["16384"]
    fp8_crt_c4 = exp7["part_7a_margin_sweep"]["fp8_crt_z12xz5"]["C=4"]["16384"]
    d7 = exp7.get("part_7d_prime_power_crt_z4xz3xz5", {})
    p7d_snap = d7.get("prime_crt_z4xz3xz5_snapped", {})
    p7d_bf16_16k = p7d_snap.get("bf16_extrapolation", {}).get("16384", 0.0)
    p7d_fp8_16k = p7d_snap.get("fp8_extrapolation", {}).get("16384", 0.0)
    p7d_smooth_16k = d7.get("prime_crt_smooth_unsnapped", {}).get("bf16_extrapolation", {}).get("16384", 0.0)

    bars_a = [
        ("Mono Z60\nFP8 C=4\n(16K)", fp8_mono_c4, "#dc2626"),
        ("CRT Z12xZ5\nFP8 C=4\n(16K)", fp8_crt_c4, "#059669"),
        ("Trained\nUnsnap\n(16K 0-rst)", p7d_smooth_16k, "#f97316"),
        ("Trained\nCRT BF16\n(16K 0-rst)", p7d_bf16_16k, "#2563eb"),
        ("Trained\nCRT FP8\n(16K 0-rst)", p7d_fp8_16k, "#0d9488"),
    ]
    sw = pw / len(bars_a)
    bw = sw * 0.56
    for i, (lbl, val, col) in enumerate(bars_a):
        cx = x0 + (i + 0.5) * sw
        bh = max(2.5, (val / max_acc) * ph)
        by = y0 + ph - bh
        parts.append(f'  <rect x="{cx - bw/2:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{col}" opacity="0.9"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f172a">{val:.1f}%</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{y0 + ph + 17 + li*14:.1f}" text-anchor="middle" font-size="10.4" fill="#334155">{esc(ln)}</text>')

    # Right panel: Exp 8 Hybrid Real Python/English Val PPL
    rx0, ry0, rpw, rph = 618, 106, 448, 250
    m_base = exp8["models"]["Hybrid-DeltaNet (8/8 Standard)"]
    m_ours = exp8["models"]["Hybrid-Wreath-DeltaNet (2/8 Wreath + 6/8 Std)"]
    parts += [
        f'  <text x="{rx0+rpw/2:.1f}" y="{ry0-34:.1f}" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">(B) 3:1 Hybrid LM on Unseen Python Stdlib (Exp 8)</text>',
        f'  <text x="{rx0+rpw/2:.1f}" y="{ry0-15:.1f}" text-anchor="middle" font-size="11" fill="#475569">Held-out modules: difflib, statistics, textwrap, csv (187 KB; +0.25% params)</text>',
        f'  <rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]
    max_ppl = max(12.0, math.ceil(max(m_base["val_ppl_real_python"], m_ours["val_ppl_real_python"]) + 1.5))
    for pv in (0, 3, 6, 9, 12):
        if pv > max_ppl:
            continue
        yy = ry0 + rph - (pv / max_ppl) * rph
        parts.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rpw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{pv}</text>')
    parts.append(
        f'  <text x="{rx0-40}" y="{ry0+rph/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {rx0-40} {ry0+rph/2:.1f})">Validation Perplexity (lower is better)</text>'
    )

    bars_b = [
        ("Hybrid-DeltaNet\n(8/8 Standard)\nVal PPL", m_base["val_ppl_real_python"], "#64748b"),
        ("Hybrid-Wreath\n(2/8 Wreath)\nVal PPL", m_ours["val_ppl_real_python"], "#059669"),
        ("Hybrid-Wreath\n(C=32 Snapped)\nVal PPL", m_ours["val_ppl_snapped_C32"], "#0284c7"),
    ]
    swb = rpw / len(bars_b)
    bwb = swb * 0.48
    for i, (lbl, val, col) in enumerate(bars_b):
        cx = rx0 + (i + 0.5) * swb
        bh = (val / max_ppl) * rph
        by = ry0 + rph - bh
        parts.append(f'  <rect x="{cx - bwb/2:.1f}" y="{by:.1f}" width="{bwb:.1f}" height="{bh:.1f}" rx="6" fill="{col}" opacity="0.9"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">{val:.3f}</text>')
        for li, ln in enumerate(lbl.split("\n")):
            parts.append(f'  <text x="{cx:.1f}" y="{ry0 + rph + 17 + li*14:.1f}" text-anchor="middle" font-size="10.5" fill="#334155">{esc(ln)}</text>')

    # Footer caption summarizing Exp 8 gates & speed
    foot = (
        f'Exp 8 Speed: DeltaNet {m_base["train_tok_per_sec"]:,} tok/s vs. Wreath {m_ours["train_tok_per_sec"]:,} tok/s '
        f'(+0.25% params) | Learned Wreath gates: L1={m_ours["wreath_gates_learned"].get("lin1_wreath_gate")}, '
        f'L2={m_ours["wreath_gates_learned"].get("lin2_wreath_gate")}'
    )
    parts.append(f'  <text x="{w/2:.1f}" y="{h - 22}" text-anchor="middle" font-size="11" fill="#475569">{esc(foot)}</text>')

    svg = svg_wrap(w, h, "\n".join(parts))
    (FIG_DIR / "fig3_crt_clock_and_hybrid_lm.svg").write_text(svg, encoding="utf-8")


def make_fig4():
    exp11 = json.loads((RES_DIR / "exp11_long_horizon_breakthroughs.json").read_text(encoding="utf-8"))
    runs = exp11["runs"]
    horizons = ["unseen_6op", "unseen_14op", "unseen_32op", "unseen_64op", "unseen_128op"]
    h_labels = ["6-op", "14-op", "32-op", "64-op", "128-op"]

    def get_curve(run_name: str, mode: str) -> list[float]:
        return [float(runs[run_name]["evaluations"][mode][h]["whole_exact"]["mean"]) for h in horizons]

    w, h = 1120, 520
    header = (
        f'  <text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="#0f172a">'
        f'Figure 4: v1.2 Multi-Seed Zero-Shot Extrapolation (5 Seeds, Greedy Eval, exp11)</text>'
    )

    p1 = draw_line_panel(
        x0=76,
        y0=102,
        pw=454,
        ph=250,
        title="(A) Whole-Answer Exact Match Across Horizons (C=8 Snapped)",
        subtitle="5 seeds [42, 123, 2026, 777, 999]; N=80 greedy, zero gold intermediates",
        x_labels=h_labels,
        x_label="Evaluation Horizon (trained on U{0..12} ops)",
        series=[
            {"label": "Wreath FP8 sim (BF16-QAT)", "values": get_curve("reflection_crt_fp8_sim", "tracker_enabled_snapped"), "color": "#059669", "width": 3.4},
            {"label": "Wreath BF16 (SO(2)^4 + S3)", "values": get_curve("reflection_crt_bf16", "tracker_enabled_snapped"), "color": "#2563eb", "width": 3.0, "dash": "6,3"},
            {"label": "Wreath FP32 (SO(2)^4 + S3)", "values": get_curve("reflection_crt_fp32", "tracker_enabled_snapped"), "color": "#0891b2", "width": 2.6, "dash": "3,3"},
            {"label": "DeltaNet Baseline (1800 st)", "values": get_curve("deltanet_baseline_fp32", "tracker_enabled_snapped"), "color": "#64748b", "width": 2.5, "dash": "4,4"},
            {"label": "exp9d Baseline (800 st)", "values": get_curve("exp9d_baseline_fp32", "tracker_enabled_snapped"), "color": "#d97706", "width": 2.2, "dash": "2,3"},
            {"label": "Same-Ckpt Tracker Off (FP32)", "values": get_curve("reflection_crt_fp32", "tracker_disabled"), "color": "#dc2626", "width": 2.4},
        ],
        legend_col2_offset=236.0,
    )

    # Panel B: Same-Checkpoint Causal Ablation bars at 64-op & 128-op across FP32 / BF16 / FP8 sim
    rx0, ry0, rpw, rph = 618, 102, 454, 250
    max_y = 116.0
    pb = [
        f'  <text x="{rx0 + rpw/2:.1f}" y="{ry0 - 34:.1f}" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">(B) Same-Checkpoint Causal Ablation (64-op &amp; 128-op)</text>',
        f'  <text x="{rx0 + rpw/2:.1f}" y="{ry0 - 15:.1f}" text-anchor="middle" font-size="11" fill="#475569">Disabling the Wreath tracker collapses the exact same checkpoint to &lt;= 1.5%</text>',
        f'  <rect x="{rx0}" y="{ry0}" width="{rpw}" height="{rph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]
    for yv in (0, 20, 40, 60, 80, 100):
        yy = ry0 + rph - (yv / max_y) * rph
        pb.append(f'  <line x1="{rx0}" y1="{yy:.1f}" x2="{rx0 + rpw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        pb.append(f'  <text x="{rx0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')
    pb.append(
        f'  <text x="{rx0 - 46:.1f}" y="{ry0 + rph/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {rx0 - 46:.1f} {ry0 + rph/2:.1f})">5-Seed Mean Exact Match (%)</text>'
    )

    groups = [
        ("FP32\n(5 seeds)", "reflection_crt_fp32"),
        ("BF16\n(5 seeds)", "reflection_crt_bf16"),
        ("FP8 sim\n(BF16-QAT)", "reflection_crt_fp8_sim"),
    ]
    bar_colors = ["#0284c7", "#059669", "#dc2626"]
    group_w = rpw / len(groups)
    bw = 34.0
    gap = 8.0
    for gi, (glabel, rkey) in enumerate(groups):
        gcx = rx0 + (gi + 0.5) * group_w
        v64 = float(runs[rkey]["evaluations"]["tracker_enabled_snapped"]["unseen_64op"]["whole_exact"]["mean"])
        v128 = float(runs[rkey]["evaluations"]["tracker_enabled_snapped"]["unseen_128op"]["whole_exact"]["mean"])
        vdis = float(runs[rkey]["evaluations"]["tracker_disabled"]["unseen_128op"]["whole_exact"]["mean"])
        vals = [v64, v128, vdis]
        start_x = gcx - (3 * bw + 2 * gap) / 2.0
        for bi, (val, col) in enumerate(zip(vals, bar_colors)):
            bx = start_x + bi * (bw + gap)
            bh = max(3.0, (val / max_y) * rph)
            by = ry0 + rph - bh
            pb.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{col}" opacity="0.9"/>')
            pb.append(f'  <text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="10.2" font-weight="700" fill="#0f172a">{val:.1f}%</text>')
        for li, ln in enumerate(glabel.split("\n")):
            pb.append(f'  <text x="{gcx:.1f}" y="{ry0 + rph + 18 + li*15:.1f}" text-anchor="middle" font-size="11.2" font-weight="600" fill="#334155">{esc(ln)}</text>')

    # Legend below Panel B
    leg_b = [
        ("64-op Enabled (C=8)", "#0284c7"),
        ("128-op Enabled (C=8)", "#059669"),
        ("128-op Disabled (Same Ckpt)", "#dc2626"),
    ]
    ly_b = ry0 + rph + 62
    for idx, (lbl, col) in enumerate(leg_b):
        col_i = idx % 2
        row_i = idx // 2
        cx = rx0 + col_i * 224.0
        cy = ly_b + row_i * 22
        pb.append(f'  <rect x="{cx:.1f}" y="{cy - 9:.1f}" width="13" height="13" rx="3" fill="{col}"/>')
        pb.append(f'  <text x="{cx + 19:.1f}" y="{cy + 2:.1f}" font-size="10.8" fill="#1e293b">{esc(lbl)}</text>')

    foot = (
        "Honest variance notes: FP32 128-op mean 87.0% includes seed=42 dip (38.8%; other 4 seeds 97.5-100%); "
        "BF16 64-op seed=2026 dipped to 88.8%; FP8 sim uses BF16-QAT training + software E4M3 eval."
    )
    footer = f'  <text x="{w/2:.1f}" y="{h - 18}" text-anchor="middle" font-size="10.6" fill="#475569">{esc(foot)}</text>'

    svg = svg_wrap(w, h, header + "\n" + p1 + "\n" + "\n".join(pb) + "\n" + footer)
    (FIG_DIR / "fig4_v12_long_horizon_multiseed.svg").write_text(svg, encoding="utf-8")


def make_fig5():
    exp12 = json.loads((RES_DIR / "exp12_unified_bpe_stdlib.json").read_text(encoding="utf-8"))
    runs = exp12["runs"]
    horizons = ["unseen_6op", "unseen_14op", "unseen_32op", "unseen_64op"]
    h_labels = ["6-op", "14-op", "32-op", "64-op"]

    def get_curve(run_name: str, mode: str) -> list[float]:
        return [float(runs[run_name]["evaluations"][mode][h]["whole_exact"]["mean"]) for h in horizons]

    w, h = 1120, 535
    header = (
        f'  <text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="18.2" font-weight="800" fill="#0f172a">'
        f'Figure 5: v1.2 Unified Real Python Stdlib + State Tracking Across Tokenizers (5 Seeds, exp12)</text>'
    )

    # Panel A: Capability-vs-Perplexity Pareto scatter (X = unseen byte-norm PPL, Y = 64-op exact %)
    x0, y0, pw, ph = 76, 102, 454, 252
    xmin, xmax = 7.0, 13.8
    ymax = 106.0

    def map_x(ppl: float) -> float:
        return x0 + ((ppl - xmin) / (xmax - xmin)) * pw

    def map_y(acc: float) -> float:
        return y0 + ph - (acc / ymax) * ph

    pa = [
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 - 34:.1f}" text-anchor="middle" font-size="14.8" font-weight="700" fill="#0f172a">(A) 64-op Capability vs. Unseen Python Stdlib PPL</text>',
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 - 15:.1f}" text-anchor="middle" font-size="11" fill="#475569">Top-left is ideal: low unseen stdlib PPL &amp; high 64-op greedy exact match</text>',
        f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>',
        # Soft shaded ideal quadrant (top-left: PPL <= 8.5, Acc >= 60%)
        f'  <rect x="{x0 + 1:.1f}" y="{y0 + 1:.1f}" width="{map_x(8.5) - x0 - 1:.1f}" height="{map_y(60.0) - y0 - 1:.1f}" fill="#ecfdf5" opacity="0.85"/>',
        f'  <text x="{x0 + 10:.1f}" y="{y0 + 30:.1f}" font-size="9.8" font-weight="700" fill="#047857">Ideal Region</text>',
    ]
    for yv in (0, 20, 40, 60, 80, 100):
        yy = map_y(yv)
        pa.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        pa.append(f'  <text x="{x0 - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')
    for xv in (7, 8, 9, 10, 11, 12, 13):
        xx = map_x(float(xv))
        pa.append(f'  <line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0 + ph}" stroke="#f1f5f9" stroke-width="1"/>')
        pa.append(f'  <text x="{xx:.1f}" y="{y0 + ph + 18:.1f}" text-anchor="middle" font-size="11" fill="#334155">{xv}</text>')
    pa.append(
        f'  <text x="{x0 - 46:.1f}" y="{y0 + ph/2:.1f}" text-anchor="middle" font-size="12" font-weight="600" '
        f'fill="#334155" transform="rotate(-90 {x0 - 46:.1f} {y0 + ph/2:.1f})">64-op Greedy Exact Match (%)</text>'
    )
    pa.append(
        f'  <text x="{x0 + pw/2:.1f}" y="{y0 + ph + 39:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Unseen Python Stdlib Byte-Normalized PPL (lower is better)</text>'
    )

    pts_spec = [
        ("unified_wreath_mixed_superbpe_op_atomic", "Wreath SuperBPE (op_atomic)", "#059669", 7.0),
        ("unified_wreath_mixed_superbpe", "Wreath SuperBPE (plain)", "#2563eb", 6.0),
        ("unified_wreath_pure_stdlib_superbpe_op_atomic", "Wreath Pure Stdlib (7.31 PPL)", "#0891b2", 5.2),
        ("deltanet_mixed_superbpe_op_atomic", "DeltaNet Mixed (op_atomic)", "#475569", 5.2),
        ("deltanet_mixed_superbpe", "DeltaNet Mixed SuperBPE", "#64748b", 5.0),
        ("deltanet_pure_stdlib_superbpe", "DeltaNet Pure Stdlib", "#94a3b8", 4.8),
        ("unified_wreath_mixed_bpe", "Wreath Plain BPE", "#d97706", 5.6),
        ("unified_wreath_mixed_byte", "Wreath Raw Byte", "#dc2626", 5.6),
    ]
    coords: dict[str, tuple[float, float, float, float]] = {}
    for rkey, lbl, col, rad in pts_spec:
        ppl = float(runs[rkey]["stdlib_ppl"]["byte_normalized_ppl"]["mean"])
        acc = float(runs[rkey]["evaluations"]["tracker_enabled_snapped"]["unseen_64op"]["whole_exact"]["mean"])
        cx, cy = map_x(ppl), map_y(acc)
        coords[rkey] = (cx, cy, ppl, acc)
        pa.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="{col}" stroke="#ffffff" stroke-width="1.6"/>')

    # Clean non-overlapping callout annotations for key points
    cx, cy, ppl, acc = coords["unified_wreath_mixed_superbpe_op_atomic"]
    pa.append(f'  <line x1="{cx + 8:.1f}" y1="{cy:.1f}" x2="{cx + 38:.1f}" y2="{cy - 8:.1f}" stroke="#059669" stroke-width="1.3"/>')
    pa.append(f'  <text x="{cx + 42:.1f}" y="{cy - 4:.1f}" font-size="10.8" font-weight="700" fill="#047857">Flagship SuperBPE (op_atomic): {ppl:.2f} PPL, {acc:.1f}%</text>')

    cx, cy, ppl, acc = coords["unified_wreath_mixed_superbpe"]
    pa.append(f'  <line x1="{cx + 7:.1f}" y1="{cy:.1f}" x2="{cx + 58:.1f}" y2="{cy + 4:.1f}" stroke="#2563eb" stroke-width="1.3"/>')
    pa.append(f'  <text x="{cx + 62:.1f}" y="{cy + 8:.1f}" font-size="10.6" font-weight="700" fill="#1d4ed8">Plain SuperBPE: {ppl:.2f} PPL, {acc:.1f}% (high std)</text>')

    cx, cy, ppl, acc = coords["unified_wreath_mixed_byte"]
    pa.append(f'  <line x1="{cx - 3:.1f}" y1="{cy - 7:.1f}" x2="{cx - 18:.1f}" y2="{cy - 28:.1f}" stroke="#dc2626" stroke-width="1.2"/>')
    pa.append(f'  <text x="{cx - 6:.1f}" y="{cy - 33:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#b91c1c">Raw Byte: {ppl:.2f} PPL, {acc:.1f}%</text>')

    cx_b, cy_b, ppl_b, acc_b = coords["unified_wreath_mixed_bpe"]
    pa.append(f'  <line x1="{cx_b + 5:.1f}" y1="{cy_b - 6:.1f}" x2="{cx_b + 38:.1f}" y2="{cy_b - 74:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,2"/>')
    pa.append(f'  <text x="{cx_b + 42:.1f}" y="{cy_b - 78:.1f}" font-size="10.4" font-weight="600" fill="#334155">DeltaNet &amp; Plain BPE cluster:</text>')
    pa.append(f'  <text x="{cx_b + 42:.1f}" y="{cy_b - 64:.1f}" font-size="10.2" fill="#475569">7.31-8.29 PPL, but &lt;= 5.3% at 64-op</text>')

    # Legend below Panel A (2 columns x 3 rows)
    leg_a = [
        ("Wreath SuperBPE (op_atomic)", "#059669"),
        ("Wreath SuperBPE (plain)", "#2563eb"),
        ("Wreath Pure Stdlib (7.31)", "#0891b2"),
        ("DeltaNet Baselines (3 arms)", "#64748b"),
        ("Wreath Plain BPE (8.29)", "#d97706"),
        ("Wreath Raw Byte (13.06)", "#dc2626"),
    ]
    ly_a = y0 + ph + 62
    for idx, (lbl, col) in enumerate(leg_a):
        col_i = idx % 2
        row_i = idx // 2
        cx_l = x0 + col_i * 234.0
        cy_l = ly_a + row_i * 21
        pa.append(f'  <circle cx="{cx_l + 6:.1f}" cy="{cy_l - 3:.1f}" r="5" fill="{col}"/>')
        pa.append(f'  <text x="{cx_l + 17:.1f}" y="{cy_l + 1:.1f}" font-size="10.6" fill="#1e293b">{esc(lbl)}</text>')

    # Panel B: Horizon scaling lines (6 -> 64-op) inside unified mixed models
    p2 = draw_line_panel(
        x0=618,
        y0=102,
        pw=454,
        ph=252,
        title="(B) Horizon Scaling Inside Unified Models (6 -> 64-op)",
        subtitle="Why SuperBPE space-bridging unlocks tracking without hurting code PPL",
        x_labels=h_labels,
        x_label="Evaluation Horizon (mixed Python stdlib + state checkpoints)",
        series=[
            {"label": "Wreath SuperBPE (op_atomic)", "values": get_curve("unified_wreath_mixed_superbpe_op_atomic", "tracker_enabled_snapped"), "color": "#059669", "width": 3.4},
            {"label": "Wreath SuperBPE (plain)", "values": get_curve("unified_wreath_mixed_superbpe", "tracker_enabled_snapped"), "color": "#2563eb", "width": 2.8, "dash": "6,3"},
            {"label": "DeltaNet SuperBPE (op_atomic)", "values": get_curve("deltanet_mixed_superbpe_op_atomic", "tracker_enabled_snapped"), "color": "#64748b", "width": 2.5, "dash": "4,4"},
            {"label": "Wreath Plain BPE", "values": get_curve("unified_wreath_mixed_bpe", "tracker_enabled_snapped"), "color": "#d97706", "width": 2.2, "dash": "4,2"},
            {"label": "Wreath Raw Byte", "values": get_curve("unified_wreath_mixed_byte", "tracker_enabled_snapped"), "color": "#dc2626", "width": 2.2, "dash": "2,3"},
            {"label": "Flagship Tracker Disabled", "values": get_curve("unified_wreath_mixed_superbpe_op_atomic", "tracker_disabled"), "color": "#9333ea", "width": 2.3},
        ],
        legend_col2_offset=236.0,
    )

    foot = (
        "Strictly unseen stdlib eval: difflib, statistics, csv, textwrap (187 KB, 0 leakage, 100% lossless round-trip). "
        "Pure-state control (918.5 PPL, 69.5% 64-op) omitted from Panel A x-axis."
    )
    footer = f'  <text x="{w/2:.1f}" y="{h - 18}" text-anchor="middle" font-size="10.6" fill="#475569">{esc(foot)}</text>'

    svg = svg_wrap(w, h, header + "\n" + "\n".join(pa) + "\n" + p2 + "\n" + footer)
    (FIG_DIR / "fig5_v12_unified_tokenizer_pareto.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated all 5 vector SVG figures in", FIG_DIR)
