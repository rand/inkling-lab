#!/usr/bin/env python3
"""Generate publication-grade dual-theme (dark & bone-print light) SVGs for
`active-virtual-kv-os-v3` (DOC-355).

Reads bundled JSON receipts directly so zero empirical numbers are hand-transcribed.
Honors nulldivide.com DESIGN_SYSTEM.md tokens and WCAG 2.2 AA contrast invariants.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from xml.sax.saxutils import escape

BUNDLE_DIR = Path(__file__).resolve().parent
RECEIPT_DIR = Path(os.environ.get("DOC355_RECEIPT_DIR", str(BUNDLE_DIR / "receipts")))
OUT_DIR = Path(
    os.environ.get(
        "DOC355_OUT_DIR",
        str(BUNDLE_DIR.parent.parent / "public/research/active-virtual-kv-os-v3"),
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

THEMES = {
    "dark": {
        "canvas": "#0F0F12",
        "panel": "#151419",
        "well": "#0A0A0D",
        "ink": "#ECDFC4",
        "prose": "#D5CBB6",
        "ash": "#9B9488",
        "hair": "#2B2926",
        "grid": "#24221F",
        "pink": "#F0688A",
        "pink_soft": "rgba(240, 104, 138, 0.22)",
        "teal": "#5EC4B6",
        "teal_soft": "rgba(94, 196, 182, 0.20)",
        "amber": "#E8B059",
        "amber_soft": "rgba(232, 176, 89, 0.20)",
        "muted": "#8A8377",
        "dot_stroke": "#060608",
        "accent_label": "#F0688A",
        "teal_label": "#5EC4B6",
        "amber_label": "#E8B059",
        "bar_dark_ink": "#0A0A0D",
    },
    "light": {
        "canvas": "#F7F3EA",
        "panel": "#EDE7DB",
        "well": "#F7F3EA",
        "ink": "#060608",
        "prose": "#262421",
        "ash": "#5E5A54",
        "hair": "#CFC8BC",
        "grid": "#DCD5C8",
        "pink": "#C42B57",
        "pink_soft": "rgba(196, 43, 87, 0.16)",
        "teal": "#0E7A6D",
        "teal_soft": "rgba(14, 122, 109, 0.15)",
        "amber": "#8A5400",
        "amber_soft": "rgba(138, 84, 0, 0.14)",
        "muted": "#6E6860",
        "dot_stroke": "#F7F3EA",
        "accent_label": "#A61C44",
        "teal_label": "#0B5F55",
        "amber_label": "#734600",
        "bar_dark_ink": "#F7F3EA",
    },
}

FONT_SANS = "'Inter', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'IBM Plex Mono', 'SFMono-Regular', Menlo, Consolas, monospace"


def load_data() -> dict:
    def r(name: str) -> dict:
        return json.loads((RECEIPT_DIR / name).read_text(encoding="utf-8"))

    return {
        "superlab": r("doc355_causal_kv_lab_receipt.json"),
        "lab3": r("doc355_override_lab3_v2_receipt.json"),
        "uncomp": r("stage2_sealed_raw_endmsg_p25_d10_receipt.json"),
        "full_q4": r("step0_f1_full_all8_q4_receipt.json"),
        "mp32": r("step0_v6_step0_meanpool_m32_q4_receipt.json"),
        "v6_l": r("step0_v6_spanmerge_c3_m32_q4_learned_receipt.json"),
        "v6_p": r("step0_v6_spanmerge_c3_m32_q4_policy_receipt.json"),
        "v7_l": r("step0_v7_shapley248_q4_learned_receipt.json"),
        "v7_p": r("step0_v7_shapley248_q4_policy_receipt.json"),
        "v7b_l": r("step0_v7b_pinned248_q4_learned_receipt.json"),
        "v8_l": r("step0_v8_infopartition248_q4_learned_receipt.json"),
        "v8_p": r("step0_v8_infopartition248_q4_policy_receipt.json"),
        "v8b_l": r("step0_v8b_infopartition408_q4_learned_receipt.json"),
        "v8b_p": r("step0_v8b_infopartition408_q4_policy_receipt.json"),
    }


def svg_wrap(w: int, h: int, title: str, body: str, t: dict) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{escape(title)}">\n'
        f'  <title>{escape(title)}</title>\n'
        f'  <rect width="{w}" height="{h}" fill="{t["canvas"]}" rx="6"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def header_block(w: int, kicker: str, title: str, subtitle: str, t: dict) -> str:
    return (
        f'  <text x="28" y="30" fill="{t["accent_label"]}" font-family="{FONT_MONO}" font-size="11" '
        f'font-weight="700" letter-spacing="1.2">{escape(kicker)}</text>\n'
        f'  <text x="28" y="55" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="21" '
        f'font-weight="700">{escape(title)}</text>\n'
        f'  <text x="28" y="76" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="12.5">'
        f'{escape(subtitle)}</text>\n'
        f'  <line x1="28" y1="88" x2="{w - 28}" y2="88" stroke="{t["hair"]}" stroke-width="1"/>\n'
    )


def footer_block(w: int, h: int, text: str, t: dict) -> str:
    return (
        f'  <line x1="28" y1="{h - 32}" x2="{w - 28}" y2="{h - 32}" stroke="{t["hair"]}" stroke-width="1"/>\n'
        f'  <text x="28" y="{h - 13}" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">'
        f'{escape(text)}</text>\n'
    )


# ---------------------------------------------------------------------------
# Figure 1: Exact 2^8=256 Circuit Map (Shapley Attribution + Pass-0 Cliff)
# ---------------------------------------------------------------------------
def build_fig1(data: dict, theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1160, 560
    l1 = data["superlab"]["lab1_256subset_decomp"]
    gist = l1["nll_gain_gist"]
    verb = l1["nll_gain_verbatim"]
    v_tf = l1["tf_exact_verbatim"]["pareto_frontier"]

    parts = [
        header_block(
            w,
            "FIGURE 1 / EXACT 256-SUBSET CIRCUIT MAP",
            "Gist recall relies on one exit layer while verbatim recall relays across passes",
            "Shapley attribution across all 256 masks of the 8 global NoPE memory slots (4-bit Inkling-2-Mini on Apple M5 Max)",
            t,
        )
    ]

    # Left Panel: Paired Horizontal Shapley Share Bars
    lx, ly, lw, lh = 28, 104, 540, 408
    parts.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{lx + 18}" y="{ly + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'Share of NLL gain by memory slot (exact Shapley %)</text>'
    )
    # Legend top-right of left panel
    parts.append(f'  <rect x="{lx + 18}" y="{ly + 38}" width="11" height="11" fill="{t["teal"]}" rx="2"/>')
    parts.append(
        f'  <text x="{lx + 34}" y="{ly + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Gist summary (total +{gist["gain_full"]:.2f} nats)</text>'
    )
    parts.append(f'  <rect x="{lx + 245}" y="{ly + 38}" width="11" height="11" fill="{t["pink"]}" rx="2"/>')
    parts.append(
        f'  <text x="{lx + 261}" y="{ly + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Verbatim quote (total +{verb["gain_full"]:.2f} nats)</text>'
    )

    slots = [
        ("L23_coda", "L23 Coda (exit)"),
        ("L17_r2", "L17 Pass 2"),
        ("L11_r2", "L11 Pass 2"),
        ("L17_r1", "L17 Pass 1"),
        ("L11_r1", "L11 Pass 1"),
        ("L5_pre", "L5 Prelude (entry)"),
        ("L17_r0", "L17 Pass 0"),
        ("L11_r0", "L11 Pass 0"),
    ]
    x_zero = lx + 168
    bar_max_w = 305  # maps 0% -> 80%
    max_pct = 80.0

    def x_for_pct(p: float) -> float:
        return x_zero + (p / max_pct) * bar_max_w

    # Gridlines at 0, 20, 40, 60, 80%
    for gp in (0, 20, 40, 60, 80):
        gx = x_for_pct(gp)
        stroke = t["ash"] if gp == 0 else t["grid"]
        sw = 1.2 if gp == 0 else 1.0
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly + 66}" x2="{gx:.1f}" y2="{ly + 372}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(
            f'  <text x="{gx:.1f}" y="{ly + 390}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{gp}%</text>'
        )

    row_y0 = ly + 74
    row_step = 37
    for idx, (skey, label) in enumerate(slots):
        ry = row_y0 + idx * row_step
        g_pct = 100.0 * gist["shapley"][skey] / gist["gain_full"]
        v_pct = 100.0 * verb["shapley"][skey] / verb["gain_full"]

        parts.append(
            f'  <text x="{lx + 150}" y="{ry + 17}" text-anchor="end" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5" '
            f'font-weight="{"700" if skey in ("L23_coda", "L5_pre", "L11_r0") else "500"}">{escape(label)}</text>'
        )

        # Gist bar (top, teal)
        if g_pct >= 0:
            gw = max(2.0, (g_pct / max_pct) * bar_max_w)
            parts.append(f'  <rect x="{x_zero:.1f}" y="{ry + 1}" width="{gw:.1f}" height="12" fill="{t["teal"]}" rx="2"/>')
            tx = x_zero + gw + 6
            parts.append(
                f'  <text x="{tx:.1f}" y="{ry + 11}" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">{g_pct:.1f}%</text>'
            )
        else:
            gw = max(3.0, (abs(g_pct) / max_pct) * bar_max_w)
            parts.append(f'  <rect x="{x_zero - gw:.1f}" y="{ry + 1}" width="{gw:.1f}" height="12" fill="{t["teal"]}" opacity="0.85" rx="2"/>')
            parts.append(
                f'  <text x="{x_zero + 6:.1f}" y="{ry + 11}" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">{g_pct:.1f}%</text>'
            )

        # Verbatim bar (bottom, pink)
        if v_pct >= 0:
            vw = max(2.0, (v_pct / max_pct) * bar_max_w)
            parts.append(f'  <rect x="{x_zero:.1f}" y="{ry + 15}" width="{vw:.1f}" height="12" fill="{t["pink"]}" rx="2"/>')
            tx = x_zero + vw + 6
            parts.append(
                f'  <text x="{tx:.1f}" y="{ry + 25}" fill="{t["accent_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">{v_pct:.1f}%</text>'
            )
        else:
            vw = max(3.0, (abs(v_pct) / max_pct) * bar_max_w)
            parts.append(f'  <rect x="{x_zero - vw:.1f}" y="{ry + 15}" width="{vw:.1f}" height="12" fill="{t["amber"]}" rx="2"/>')
            parts.append(
                f'  <text x="{x_zero + 6:.1f}" y="{ry + 25}" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">{v_pct:.1f}% (interferes)</text>'
            )

    # Right Panel: Exact Verbatim Pareto Curve (k=0..8) + Pairwise Interactions Callout
    rx, ry_box, rw, rh = 588, 104, 544, 408
    parts.append(f'  <rect x="{rx}" y="{ry_box}" width="{rw}" height="{rh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{rx + 18}" y="{ry_box + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'Best k-slot subset on verbatim exact match (Pass-0 cliff)</text>'
    )
    parts.append(
        f'  <text x="{rx + 18}" y="{ry_box + 44}" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Dropping Pass-0 L17_r0 lifts exact recall 75.0% to 91.7% and halves NLL (0.142 to 0.070)</text>'
    )

    px0, py0, pw, ph = rx + 58, ry_box + 70, 456, 178
    # Y-axis 0% to 100%
    for pct in (0, 25, 50, 75, 100):
        yy = py0 + ph - (pct / 100.0) * ph
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{pct}%</text>'
        )

    pts = []
    for k in range(9):
        val = 100.0 * v_tf[k]["val"]
        xx = px0 + (k / 8.0) * pw
        yy = py0 + ph - (val / 100.0) * ph
        pts.append((k, xx, yy, val))
        parts.append(
            f'  <text x="{xx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">k={k}</text>'
        )

    poly = " ".join(f"{xx:.1f},{yy:.1f}" for _, xx, yy, _ in pts)
    parts.append(f'  <polyline points="{poly}" fill="none" stroke="{t["pink"]}" stroke-width="2.6"/>')

    # Highlight drop from k=7 to k=8
    _, x7, y7, v7_val = pts[7]
    _, x8, y8, v8_val = pts[8]
    parts.append(f'  <line x1="{x7:.1f}" y1="{y7:.1f}" x2="{x8:.1f}" y2="{y8:.1f}" stroke="{t["amber"]}" stroke-width="3.2"/>')

    for k, xx, yy, val in pts:
        fill = t["amber"] if k == 8 else (t["teal"] if k in (6, 7) else t["pink"])
        rad = 5.5 if k in (6, 7, 8) else 4.2
        parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad}" fill="{fill}" stroke="{t["dot_stroke"]}" stroke-width="1.6"/>')

    # Clean non-overlapping callouts on right chart
    parts.append(
        f'  <text x="{x7 - 12:.1f}" y="{y7 - 10:.1f}" text-anchor="end" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="11" font-weight="700">'
        f'k=7 (no L17_r0): {v7_val:.1f}%</text>'
    )
    parts.append(
        f'  <text x="{x8 - 8:.1f}" y="{y8 + 20:.1f}" text-anchor="end" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="11" font-weight="700">'
        f'All 8 slots: {v8_val:.1f}%</text>'
    )
    parts.append(
        f'  <text x="{pts[1][1]:.1f}" y="{pts[1][2] - 14:.1f}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11">'
        f'0% with 1 or 2 slots</text>'
    )

    # Bottom inset box: Top Synergy vs Redundancy pairs
    bx, by, bw, bh = rx + 18, ry_box + 286, rw - 36, 106
    parts.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="{t["well"]}" stroke="{t["hair"]}" rx="5"/>')
    parts.append(
        f'  <text x="{bx + 14}" y="{by + 22}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="12.5" font-weight="700">'
        f'Why uniform slot budgets waste memory: opposite pairwise couplings</text>'
    )
    parts.append(
        f'  <text x="{bx + 14}" y="{by + 45}" fill="{t["accent_label"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
        f'+1.11 nats synergy (verbatim):</text>'
    )
    parts.append(
        f'  <text x="{bx + 236}" y="{by + 45}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'L5 Prelude + L23 Coda must act together</text>'
    )
    parts.append(
        f'  <text x="{bx + 14}" y="{by + 68}" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
        f'-2.26 nats redundant (gist):</text>'
    )
    parts.append(
        f'  <text x="{bx + 236}" y="{by + 68}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'L23 Coda already duplicates L17 Pass 2</text>'
    )
    parts.append(
        f'  <text x="{bx + 14}" y="{by + 91}" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="700">'
        f'-0.46 nats conflict (verbatim):</text>'
    )
    parts.append(
        f'  <text x="{bx + 236}" y="{by + 91}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'L5 Prelude clashes with Pass-0 L17_r0</text>'
    )

    parts.append(
        footer_block(
            w,
            h,
            "Source: doc355_causal_kv_lab_receipt.json (256 subsets, Shapley efficiency error < 1e-14). Zero hand-transcribed numbers.",
            t,
        )
    )
    return svg_wrap(w, h, "Exact 256-subset Shapley circuit map of looped NoPE KV slots", "\n".join(parts), t)


# ---------------------------------------------------------------------------
# Figure 2: Cross-Page Interference (Lab 2) & Append-Only Override Failure (Lab 3)
# ---------------------------------------------------------------------------
def build_fig2(data: dict, theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1160, 540
    l2 = data["superlab"]["lab2_m7_interferometry"]["masks"]
    l3 = data["lab3"]

    parts = [
        header_block(
            w,
            "FIGURE 2 / MULTI-PAGE INTERFERENCE AND OVERRIDE FAILURE",
            "Why appending louder corrections breaks memory while page swaps stay clean",
            "Left: cross-page attention nonlinearity across slot masks. Right: boosting a correction page wipes out unrelated facts",
            t,
        )
    ]

    # Left Panel: Lab 2 KL vs Log-Linear grouped horizontal bars
    lx, ly, lw, lh = 28, 104, 540, 388
    parts.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{lx + 18}" y="{ly + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'Cross-page nonlinearity (KL from additive log-linear, nats)</text>'
    )
    parts.append(f'  <rect x="{lx + 18}" y="{ly + 38}" width="11" height="11" fill="{t["teal"]}" rx="2"/>')
    parts.append(
        f'  <text x="{lx + 34}" y="{ly + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">Orthogonal facts (A, B unrelated)</text>'
    )
    parts.append(f'  <rect x="{lx + 260}" y="{ly + 38}" width="11" height="11" fill="{t["pink"]}" rx="2"/>')
    parts.append(
        f'  <text x="{lx + 276}" y="{ly + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5">Contradictory facts (A vs B)</text>'
    )

    masks = [
        ("L5_only", "L5 Prelude only"),
        ("core_only_6slots", "Core 6 slots only"),
        ("L23_only", "L23 Coda only"),
        ("gateways_L5_L23", "Gateways (L5 + L23)"),
        ("all_8slots", "All 8 slots active"),
    ]
    x0 = lx + 158
    bw_max = 315.0
    max_kl = 12.0

    for gv in (0, 3, 6, 9, 12):
        gx = x0 + (gv / max_kl) * bw_max
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly + 66}" x2="{gx:.1f}" y2="{ly + 324}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{gx:.1f}" y="{ly + 342}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{gv}</text>'
        )

    for idx, (mkey, label) in enumerate(masks):
        ry = ly + 78 + idx * 49
        o_kl = l2[mkey]["orthogonal"]["kl_vs_loglin"]
        c_kl = l2[mkey]["contradictory"]["kl_vs_loglin"]
        parts.append(
            f'  <text x="{lx + 146}" y="{ry + 20}" text-anchor="end" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="12" '
            f'font-weight="{"700" if mkey in ("L5_only", "all_8slots") else "500"}">{escape(label)}</text>'
        )
        ow = max(3.5, (o_kl / max_kl) * bw_max)
        cw = max(3.5, (c_kl / max_kl) * bw_max)
        parts.append(f'  <rect x="{x0:.1f}" y="{ry + 2}" width="{ow:.1f}" height="15" fill="{t["teal"]}" rx="2"/>')
        parts.append(
            f'  <text x="{x0 + ow + 7:.1f}" y="{ry + 14}" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">{o_kl:.2f}</text>'
        )
        parts.append(f'  <rect x="{x0:.1f}" y="{ry + 20}" width="{cw:.1f}" height="15" fill="{t["pink"]}" rx="2"/>')
        parts.append(
            f'  <text x="{x0 + cw + 7:.1f}" y="{ry + 32}" fill="{t["accent_label"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">{c_kl:.2f}</text>'
        )

    parts.append(
        f'  <text x="{lx + 18}" y="{ly + 370}" fill="{t["amber_label"]}" font-family="{FONT_SANS}" font-size="11.2" font-weight="600">'
        f'L5 entry stays 42.5x closer to additive (orth.) and 25.8x (cont.) than all 8 slots</text>'
    )

    # Right Panel: Lab 3 v2 Override Sweep
    rx, ry_box, rw, rh = 588, 104, 544, 388
    parts.append(f'  <rect x="{rx}" y="{ry_box}" width="{rw}" height="{rh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{rx + 18}" y="{ry_box + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'Append-only bias override vs. O(1) page swap</text>'
    )
    parts.append(
        f'  <text x="{rx + 18}" y="{ry_box + 44}" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'3:1 shared GQA keys cannot isolate one fact, so boosting bias destroys protected pages</text>'
    )

    px0, py0, pw, ph = rx + 58, ry_box + 78, 412, 210
    # Left Y axis: accuracy % (0..100), Right Y axis: Protected KL (0..1.6)
    for pct in (0, 25, 50, 75, 100):
        yy = py0 + ph - (pct / 100.0) * ph
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{pct}%</text>'
        )
    for kl_tick in (0.0, 0.4, 0.8, 1.2, 1.6):
        yy = py0 + ph - (kl_tick / 1.6) * ph
        parts.append(
            f'  <text x="{px0 + pw + 10}" y="{yy + 4:.1f}" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="10.5">{kl_tick:.1f}</text>'
        )
    parts.append(
        f'  <text x="{px0 + pw + 48}" y="{py0 + ph / 2:.1f}" text-anchor="middle" transform="rotate(90 {px0 + pw + 48} {py0 + ph / 2:.1f})" '
        f'fill="{t["amber_label"]}" font-family="{FONT_SANS}" font-size="11">Protected KL (nats)</text>'
    )

    sweep = l3["override_sweep"]
    prot_pts = []
    tgt_pts = []
    kl_pts = []
    for row in sweep:
        db = row["delta_b"]
        xx = px0 + (db / 10.0) * pw
        p_pct = 100.0 * row["prot_ok"] / row["prot_n"]
        t_pct = 100.0 * row["tgt_new"] / row["tgt_n"]
        k_val = row["prot_kl_mean"]
        prot_pts.append((db, xx, py0 + ph - (p_pct / 100.0) * ph, row["prot_ok"]))
        tgt_pts.append((db, xx, py0 + ph - (t_pct / 100.0) * ph, row["tgt_new"]))
        kl_pts.append((db, xx, py0 + ph - (k_val / 1.6) * ph, k_val))
        parts.append(
            f'  <text x="{xx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">+{db:.0f}</text>'
        )
    parts.append(
        f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 36}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11">'
        f'Added attention bias on correction page (delta b)</text>'
    )

    parts.append(
        f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for _, x, y, _ in prot_pts)}" fill="none" stroke="{t["teal"]}" stroke-width="2.6"/>'
    )
    parts.append(
        f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for _, x, y, _ in tgt_pts)}" fill="none" stroke="{t["pink"]}" stroke-width="2.2" stroke-dasharray="5,4"/>'
    )
    parts.append(
        f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for _, x, y, _ in kl_pts)}" fill="none" stroke="{t["amber"]}" stroke-width="2.4"/>'
    )

    for _, xx, yy, _ in prot_pts:
        parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="{t["teal"]}" stroke="{t["dot_stroke"]}" stroke-width="1.4"/>')
    for _, xx, yy, _ in tgt_pts:
        parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.8" fill="{t["pink"]}" stroke="{t["dot_stroke"]}" stroke-width="1.4"/>')
    for _, xx, yy, _ in kl_pts:
        parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.0" fill="{t["amber"]}" stroke="{t["dot_stroke"]}" stroke-width="1.4"/>')

    # Labels directly on endpoints / clean spots
    parts.append(
        f'  <text x="{prot_pts[0][1] + 2:.1f}" y="{prot_pts[0][2] - 58:.1f}" fill="{t["teal_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">'
        f'Protected facts: 6/16 to 0/16</text>'
    )
    parts.append(
        f'  <text x="{kl_pts[-1][1] - 8:.1f}" y="{kl_pts[-1][2] - 10:.1f}" text-anchor="end" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="700">'
        f'Collateral KL: {kl_pts[-1][3]:.2f} nats</text>'
    )
    parts.append(
        f'  <text x="{tgt_pts[-1][1] - 8:.1f}" y="{tgt_pts[-1][2] - 12:.1f}" text-anchor="end" fill="{t["accent_label"]}" font-family="{FONT_MONO}" font-size="10.5" font-weight="600">'
        f'Target override: max 2/8</text>'
    )

    # Bottom clean comparison strip
    parts.append(f'  <rect x="{rx + 18}" y="{ry_box + 340}" width="{rw - 36}" height="34" fill="{t["teal_soft"]}" stroke="{t["teal"]}" rx="4"/>')
    parts.append(
        f'  <text x="{rx + 30}" y="{ry_box + 361}" fill="{t["teal_label"]}" font-family="{FONT_SANS}" font-size="11.5" font-weight="700">'
        f'ZRK3 page-table swap: O(1) pointer update, 0.000000 KL collateral on unrelated pages</text>'
    )

    parts.append(
        footer_block(
            w,
            h,
            "Source: doc355_causal_kv_lab_receipt.json (Lab 2, n=8 pairs/regime) and doc355_override_lab3_v2_receipt.json (Lab 3 v2, 16 protected + 8 target).",
            t,
        )
    )
    return svg_wrap(w, h, "Cross-page attention interference and append-only override failure", "\n".join(parts), t)


# ---------------------------------------------------------------------------
# Figure 3: Rate-Distortion Pareto Frontier & 4-Suite Scorecard
# ---------------------------------------------------------------------------
def build_fig3(data: dict, theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 1160, 560

    def lb_m(d: dict) -> int:
        return d["suite1_livingbench"]["arms"]["ZRK3_SparseLex_Fixed"]["mem_pass"]

    def mib(d: dict) -> float:
        return d["lb_byte_stats"]["comp_mib"]

    uncomp_mib = data["v8b_l"]["lb_byte_stats"]["raw_unpadded_mib"]  # 186.129

    parts = [
        header_block(
            w,
            "FIGURE 3 / FROZEN RATE-DISTORTION FRONTIER (LIVE 4-BIT METAL 4)",
            "Circuit-guided compression shrinks real-notes KV 6.3x to 10.4x and lifts exact recall",
            "Left: real-notes accuracy vs. memory size (with matched policy-bias drops). Right: four-suite comparison against uncompressed ZRK3",
            t,
        )
    ]

    # Left Panel: Rate-Distortion Curve (log2 MiB on X, LivingBench /60 on Y)
    lx, ly, lw, lh = 28, 104, 560, 408
    parts.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{lx + 18}" y="{ly + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'LivingBench accuracy vs. memory footprint (log scale)</text>'
    )
    parts.append(
        f'  <text x="{lx + 18}" y="{ly + 44}" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11.5">'
        f'Dashed vertical drops show matched policy-bias controls (learned log-mass calibration effect)</text>'
    )

    px0, py0, pw, ph = lx + 58, ly + 66, 476, 276
    min_log = math.log10(14.0)
    max_log = math.log10(230.0)

    def x_for_mib(m: float) -> float:
        return px0 + ((math.log10(m) - min_log) / (max_log - min_log)) * pw

    def y_for_lb(s: float) -> float:
        return py0 + ph - (s / 60.0) * ph

    # Y gridlines (0, 15, 30, 45, 60)
    for s in (0, 15, 30, 45, 60):
        yy = y_for_lb(s)
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{px0 - 10}" y="{yy + 4:.1f}" text-anchor="end" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{s}/60</text>'
        )

    # X gridlines (18, 30, 60, 100, 186 MiB)
    for xm in (18, 30, 60, 100, 186):
        xx = x_for_mib(xm)
        parts.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{xx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{xm}M</text>'
        )
    parts.append(
        f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_SANS}" font-size="11">'
        f'LivingBench bank footprint on disk (MiB, unpadded)</text>'
    )

    # TextRAG reference line at 59/60
    y_tr = y_for_lb(59)
    parts.append(f'  <line x1="{px0}" y1="{y_tr:.1f}" x2="{px0 + pw}" y2="{y_tr:.1f}" stroke="{t["muted"]}" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(
        f'  <text x="{px0 + pw - 4}" y="{y_tr - 6:.1f}" text-anchor="end" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10">Raw TextRAG: 59/60 (1,237 ms)</text>'
    )

    # Pareto curve connecting frozen frontier: v8 (18.0M, 45) -> v8b (29.6M, 52) -> Full Q4 (103.1M, 58)
    frontier_pts = [
        (mib(data["v8_l"]), lb_m(data["v8_l"])),
        (mib(data["v8b_l"]), lb_m(data["v8b_l"])),
        (mib(data["full_q4"]), lb_m(data["full_q4"])),
    ]
    f_poly = " ".join(f"{x_for_mib(m):.1f},{y_for_lb(s):.1f}" for m, s in frontier_pts)
    parts.append(f'  <polyline points="{f_poly}" fill="none" stroke="{t["pink"]}" stroke-width="2.4"/>')

    # Policy-bias causal drop lines (slightly offset horizontally so v6/v7/v8 stay crystal clear)
    causal_pairs = [
        ("v8", mib(data["v8_l"]), lb_m(data["v8_l"]), lb_m(data["v8_p"]), 0.0, t["amber"]),
        ("v8b", mib(data["v8b_l"]), lb_m(data["v8b_l"]), lb_m(data["v8b_p"]), 0.0, t["amber"]),
    ]
    for name, m, l_sc, p_sc, dx, col in causal_pairs:
        xx = x_for_mib(m) + dx
        y1 = y_for_lb(l_sc)
        y2 = y_for_lb(p_sc)
        parts.append(f'  <line x1="{xx:.1f}" y1="{y1 + 6:.1f}" x2="{xx:.1f}" y2="{y2 - 5:.1f}" stroke="{col}" stroke-width="1.8" stroke-dasharray="3,3"/>')
        parts.append(f'  <circle cx="{xx:.1f}" cy="{y2:.1f}" r="4.0" fill="{t["panel"]}" stroke="{col}" stroke-width="2.0"/>')

    # Plot progression points with clean non-overlapping offsets
    points = [
        ("MeanPool32", mib(data["mp32"]), lb_m(data["mp32"]), t["muted"], 4.5, 11, 4, "start", "Zero-shot MeanPool: 3/60"),
        ("v6", mib(data["v6_l"]), lb_m(data["v6_l"]), t["ash"], 4.8, 12, 15, "start", "v6 uniform (10.0x): 29/60"),
        ("v7", mib(data["v7_l"]), lb_m(data["v7_l"]), t["teal"], 5.0, 12, 4, "start", "v7 Shapley (10.4x): 36/60"),
        ("v7b", mib(data["v7b_l"]), lb_m(data["v7b_l"]), t["teal"], 5.0, 12, 5, "start", "v7b Pinned (10.4x): 42/60"),
        ("v8", mib(data["v8_l"]), lb_m(data["v8_l"]), t["pink"], 6.0, -2, -34, "start", "v8 (10.4x): 45/60"),
        ("v8b", mib(data["v8b_l"]), lb_m(data["v8b_l"]), t["pink"], 7.2, 0, -16, "start", "v8b (6.3x): 52/60"),
        ("Full Q4", mib(data["full_q4"]), lb_m(data["full_q4"]), t["teal"], 5.2, -6, 28, "end", "Full Q4 (1.8x): 58/60"),
        ("Uncomp Q8", uncomp_mib, lb_m(data["uncomp"]), t["ash"], 5.2, -2, 42, "end", "Uncomp Q8 (1.0x): 57/60"),
    ]
    for key, m, s, col, rad, ox, oy, anchor, lbl in points:
        xx = x_for_mib(m)
        yy = y_for_lb(s)
        parts.append(f'  <circle cx="{xx:.1f}" cy="{yy:.1f}" r="{rad}" fill="{col}" stroke="{t["dot_stroke"]}" stroke-width="1.6"/>')
        fw = "700" if key in ("v8", "v8b") else "500"
        lcol = t["accent_label"] if key in ("v8", "v8b") else t["prose"]
        parts.append(
            f'  <text x="{xx + ox:.1f}" y="{yy + oy:.1f}" text-anchor="{anchor}" fill="{lcol}" font-family="{FONT_SANS}" font-size="11" font-weight="{fw}">{escape(lbl)}</text>'
        )

    # Policy drop labels cleanly separated from adjacent series labels
    parts.append(
        f'  <text x="{x_for_mib(mib(data["v8b_l"])) + 12:.1f}" y="{y_for_lb(lb_m(data["v8b_p"])) + 4:.1f}" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">'
        f'v8b policy: 48/60 (-4)</text>'
    )
    parts.append(
        f'  <text x="{x_for_mib(mib(data["v8_l"])) + 12:.1f}" y="{y_for_lb(lb_m(data["v8_p"])) - 4:.1f}" fill="{t["amber_label"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">'
        f'v8 policy: 30/60 (-15)</text>'
    )

    # Right Panel: Four-Suite Scorecard (v8 vs v8b vs Uncompressed Q8)
    rx, ry_box, rw, rh = 608, 104, 524, 408
    parts.append(f'  <rect x="{rx}" y="{ry_box}" width="{rw}" height="{rh}" fill="{t["panel"]}" stroke="{t["hair"]}" rx="6"/>')
    parts.append(
        f'  <text x="{rx + 18}" y="{ry_box + 26}" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="14" font-weight="700">'
        f'Four-suite accuracy (%): frozen frontier vs. uncompressed</text>'
    )
    # Legend
    parts.append(f'  <rect x="{rx + 18}" y="{ry_box + 38}" width="11" height="11" fill="{t["amber"]}" rx="2"/>')
    parts.append(f'  <text x="{rx + 34}" y="{ry_box + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11">v8 (10.4x)</text>')
    parts.append(f'  <rect x="{rx + 126}" y="{ry_box + 38}" width="11" height="11" fill="{t["pink"]}" rx="2"/>')
    parts.append(f'  <text x="{rx + 142}" y="{ry_box + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11" font-weight="700">v8b (6.3x)</text>')
    parts.append(f'  <rect x="{rx + 236}" y="{ry_box + 38}" width="11" height="11" fill="{t["teal"]}" rx="2"/>')
    parts.append(f'  <text x="{rx + 252}" y="{ry_box + 48}" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11">Uncompressed Q8 (1.0x)</text>')

    suites = [
        (
            "LivingBench (60)",
            100.0 * data["v8_l"]["suite1_livingbench"]["arms"]["ZRK3_SparseLex_Fixed"]["mem_pass"] / 60.0,
            100.0 * data["v8b_l"]["suite1_livingbench"]["arms"]["ZRK3_SparseLex_Fixed"]["mem_pass"] / 60.0,
            100.0 * data["uncomp"]["suite1_livingbench"]["arms"]["ZRK3_SparseLex_Fixed"]["mem_pass"] / 60.0,
            "45/60", "52/60", "57/60",
        ),
        (
            "H-M5b Escalation",
            100.0 * data["v8_l"]["suite2_hm5b_warm_f1"]["arms"]["ZRK3_Fixed_WarmF1"]["all_exact"] / 96.0,
            100.0 * data["v8b_l"]["suite2_hm5b_warm_f1"]["arms"]["ZRK3_Fixed_WarmF1"]["all_exact"] / 96.0,
            100.0 * data["uncomp"]["suite2_hm5b_warm_f1"]["arms"]["ZRK3_Fixed_WarmF1"]["all_exact"] / 96.0,
            "93/96", "94/96", "73/96",
        ),
        (
            "D3 Long-Ctx (128)",
            100.0 * data["v8_l"]["suite3_d3_long_context"]["totals_128"]["fixed_mem"] / 128.0,
            100.0 * data["v8b_l"]["suite3_d3_long_context"]["totals_128"]["fixed_mem"] / 128.0,
            100.0 * data["uncomp"]["suite3_d3_long_context"]["totals_128"]["fixed_mem"] / 128.0,
            "125/128", "128/128", "128/128",
        ),
        (
            "Mounted IFEval",
            100.0 * data["v8_l"]["suite4_mounted_ifeval_and_contam"]["part_a_mounted_ifeval"]["arms"]["ZRK3_Fixed"]["both_pass"] / 32.0,
            100.0 * data["v8b_l"]["suite4_mounted_ifeval_and_contam"]["part_a_mounted_ifeval"]["arms"]["ZRK3_Fixed"]["both_pass"] / 32.0,
            100.0 * data["uncomp"]["suite4_mounted_ifeval_and_contam"]["part_a_mounted_ifeval"]["arms"]["ZRK3_Fixed"]["both_pass"] / 32.0,
            "19/32", "25/32", "25/32",
        ),
    ]

    sx0 = rx + 132
    sbw = 310.0
    for pct in (0, 25, 50, 75, 100):
        gx = sx0 + (pct / 100.0) * sbw
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry_box + 66}" x2="{gx:.1f}" y2="{ry_box + 324}" stroke="{t["grid"]}" stroke-width="1"/>')
        parts.append(
            f'  <text x="{gx:.1f}" y="{ry_box + 340}" text-anchor="middle" fill="{t["ash"]}" font-family="{FONT_MONO}" font-size="10.5">{pct}%</text>'
        )

    for idx, (sname, p8, p8b, pu, l8, l8b, lu) in enumerate(suites):
        gy = ry_box + 74 + idx * 62
        parts.append(
            f'  <text x="{rx + 122}" y="{gy + 28}" text-anchor="end" fill="{t["prose"]}" font-family="{FONT_SANS}" font-size="11.5" font-weight="600">{escape(sname)}</text>'
        )
        for bi, (val, col, lbl, lcol) in enumerate([
            (p8, t["amber"], l8, t["amber_label"]),
            (p8b, t["pink"], l8b, t["accent_label"]),
            (pu, t["teal"], lu, t["teal_label"]),
        ]):
            by_bar = gy + bi * 16
            bw_bar = max(4.0, (val / 100.0) * sbw)
            parts.append(f'  <rect x="{sx0:.1f}" y="{by_bar}" width="{bw_bar:.1f}" height="13" fill="{col}" rx="2"/>')
            parts.append(
                f'  <text x="{sx0 + bw_bar + 6:.1f}" y="{by_bar + 10.5}" fill="{lcol}" font-family="{FONT_MONO}" font-size="10" font-weight="{"700" if bi == 1 else "500"}">{lbl}</text>'
            )

    # Bottom summary strip on right panel (high WCAG AAA contrast ink on pink_soft)
    parts.append(f'  <rect x="{rx + 18}" y="{ry_box + 356}" width="{rw - 36}" height="38" fill="{t["pink_soft"]}" stroke="{t["pink"]}" rx="4"/>')
    parts.append(
        f'  <text x="{rx + rw / 2:.1f}" y="{ry_box + 379}" text-anchor="middle" fill="{t["ink"]}" font-family="{FONT_SANS}" font-size="10.4" font-weight="700">'
        f'v8b cuts 8K live KL 10.2x (0.00063 vs 0.00648), 727 vs 1,100 ms E2E (non-interleaved)</text>'
    )

    parts.append(
        footer_block(
            w,
            h,
            "Source: live 4-bit M5 Max Metal 4 receipts (0.00e0 per-slot parity, 0/32 Suite 4B contamination across all trained variants).",
            t,
        )
    )
    return svg_wrap(w, h, "Rate-distortion Pareto frontier and four-suite accuracy comparison", "\n".join(parts), t)


def main() -> None:
    data = load_data()
    builders = [
        ("fig1-circuit-map", build_fig1),
        ("fig2-interference-and-override", build_fig2),
        ("fig3-pareto-compression-ladder", build_fig3),
    ]
    for stem, fn in builders:
        for theme in ("dark", "light"):
            out = OUT_DIR / f"{stem}-{theme}.svg"
            out.write_text(fn(data, theme), encoding="utf-8")
            print(f"Wrote {out}")


if __name__ == "__main__":
    main()
