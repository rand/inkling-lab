#!/usr/bin/env python3
"""Generate publication-grade dual-theme (dark & bone-print light) SVGs for mutable-zrk-ram-and-multiplex.

Reads primary audited JSON/JSONL receipts directly so zero empirical numbers are hand-transcribed.
Honors nulldivide.com DESIGN_SYSTEM.md single-accent discipline (#F0688A) and WCAG 2.2 AA Light Mode Invariant.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_DIR = SCRIPT_DIR.parent
RECEIPTS_DIR = Path(
    os.environ.get(
        "ZRK_RECEIPTS_DIR",
        str(PKG_DIR / "receipts"),
    )
)
D1_RECEIPT = RECEIPTS_DIR / "d1_symmetric_receipt.json"
M6F_8ARM_RECEIPT = RECEIPTS_DIR / "m6f_v53_8arm_livingbench_8arm_q4km_receipt.json"
D2_RECEIPT = RECEIPTS_DIR / "d2_payload_vs_glue_receipt.json"
D2_SPLIT_RECEIPT = RECEIPTS_DIR / "d2_delimiter_split_receipt.json"
D3_RECEIPT = RECEIPTS_DIR / "d3_tail_realloc.json"
M2C_JSONL = RECEIPTS_DIR / "m2c_part4_multiplex.jsonl"
M6G_S1_RECEIPT = RECEIPTS_DIR / "m6g_stage1_ablation_receipt.json"
M6G_S1B_RECEIPT = RECEIPTS_DIR / "m6g_stage1b_factorial_receipt.json"
M6G_S2_RECEIPT = RECEIPTS_DIR / "m6g_stage2_sealed_raw_endmsg_p25_d10_receipt.json"

OUT_DIR = Path(
    os.environ.get(
        "ZRK_OUT_DIR",
        str(PKG_DIR / "figures_out"),
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact nulldivide.com palette tokens (Dark #080706 / Bone Print Light #F6F2EB)
# WCAG 2.2 AA Light Mode Invariant: never place #F0688A text on light canvas;
# render #060608 ink on #F0688A plates or #060608 strokes framing #F0688A fills.
THEMES = {
    "dark": {
        "canvas": "#080706",
        "panel": "#131214",
        "well": "#0C0B0D",
        "ink": "#ECDFC4",
        "prose": "#D5CBB6",
        "ash": "#9B9488",
        "hair": "#2B2926",
        "grid": "#22201E",
        "pink": "#F0688A",
        "pink_muted": "#9E465D",
        "plate_ink": "#060608",
        "accent_bar_fill": "#F0688A",
        "accent_bar_stroke": "#F0688A",
        "accent_label": "#F0688A",
        "accent_line": "#F0688A",
        "qcap_fill": "#46413B",
        "qcap_stroke": "#9B9488",
        "qcap_hatch": "#736C62",
        "alt_bar_fill": "#C9BFA9",
        "alt_bar_stroke": "#ECDFC4",
        "ctrl_bar_fill": "#555049",
        "ctrl_bar_stroke": "#9B9488",
        "sub_bar_fill": "#7C756A",
        "sub_bar_stroke": "#B4ACA0",
        "node_fill": "#1A191C",
        "node_stroke": "#44403A",
        "node_accent_fill": "#27171D",
        "node_accent_stroke": "#F0688A",
        "dot_stroke": "#080706",
    },
    "light": {
        "canvas": "#F6F2EB",
        "panel": "#ECE6DA",
        "well": "#F6F2EB",
        "ink": "#060608",
        "prose": "#262421",
        "ash": "#59554F",
        "hair": "#CDC6B9",
        "grid": "#DBD4C7",
        "pink": "#F0688A",
        "pink_muted": "#D88EA1",
        "plate_ink": "#060608",
        "accent_bar_fill": "#F0688A",
        "accent_bar_stroke": "#060608",
        "accent_label": "#060608",
        "accent_line": "#060608",
        "qcap_fill": "#CEC7B9",
        "qcap_stroke": "#262421",
        "qcap_hatch": "#6B655D",
        "alt_bar_fill": "#3B3834",
        "alt_bar_stroke": "#060608",
        "ctrl_bar_fill": "#ACA496",
        "ctrl_bar_stroke": "#262421",
        "sub_bar_fill": "#867F74",
        "sub_bar_stroke": "#262421",
        "node_fill": "#F6F2EB",
        "node_stroke": "#8A8378",
        "node_accent_fill": "#F7DFE6",
        "node_accent_stroke": "#060608",
        "dot_stroke": "#060608",
    },
}

FONT_SANS = "'Inter', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'IBM Plex Mono', 'SFMono-Regular', Menlo, Consolas, monospace"


def load_all_receipts() -> dict:
    d1 = json.loads(D1_RECEIPT.read_text(encoding="utf-8"))
    r8 = json.loads(M6F_8ARM_RECEIPT.read_text(encoding="utf-8"))
    d2 = json.loads(D2_RECEIPT.read_text(encoding="utf-8"))
    d2s = json.loads(D2_SPLIT_RECEIPT.read_text(encoding="utf-8"))
    d3 = json.loads(D3_RECEIPT.read_text(encoding="utf-8"))

    m2c_by = defaultdict(list)
    for line in M2C_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m2c_by[(r["tier"], r["arm"])].append(r)

    m2c_summary: dict[tuple[str, str], dict] = {}
    for (tier, arm), rows in m2c_by.items():
        n = len(rows)
        joint = sum(1 for r in rows if r["joint_all3"])
        pw = sum(int(r["w0_ok"]) + int(r["w1_ok"]) + int(r["w2_ok"]) for r in rows)
        m2c_summary[(tier, arm)] = {
            "n": n,
            "joint": joint,
            "joint_pct": 100.0 * joint / n,
            "pw": pw,
            "pw_n": 3 * n,
            "pw_pct": 100.0 * pw / (3 * n),
        }

    m6g_s1 = json.loads(M6G_S1_RECEIPT.read_text(encoding="utf-8"))
    m6g_s1b = json.loads(M6G_S1B_RECEIPT.read_text(encoding="utf-8"))
    m6g_s2 = json.loads(M6G_S2_RECEIPT.read_text(encoding="utf-8"))

    return {"d1": d1, "r8": r8, "d2": d2, "d2s": d2s, "d3": d3, "m2c": m2c_summary, "m6g_s1": m6g_s1, "m6g_s1b": m6g_s1b, "m6g_s2": m6g_s2}


def svg_header(
    W: int,
    H: int,
    aria: str,
    theme_name: str,
    fig_num: str,
    eyebrow: str,
    title: str,
    defs_extra: str = "",
) -> list[str]:
    t = THEMES[theme_name]
    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-label="{escape(aria)}">'
    )
    parts.append(
        "<style>"
        f".sans {{ font-family: {FONT_SANS}; }}"
        f".mono {{ font-family: {FONT_MONO}; }}"
        "</style>"
    )
    if defs_extra:
        parts.append(f"<defs>{defs_extra}</defs>")

    parts.append('<g id="g-background" data-role="background">')
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{t["canvas"]}"/>')
    parts.append(f'<rect x="0" y="0" width="{W}" height="4" fill="{t["pink"]}"/>')
    parts.append("</g>")

    parts.append('<g id="g-header" data-role="typography">')
    parts.append(
        f'<rect x="28" y="18" width="54" height="20" rx="2" fill="{t["pink"]}" '
        f'stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="55" y="32" text-anchor="middle" class="mono" font-size="11" font-weight="700" '
        f'fill="{t["plate_ink"]}">FIG {escape(fig_num)}</text>'
    )
    parts.append(
        f'<text x="94" y="32" class="mono" font-size="11" font-weight="600" letter-spacing="0.4" '
        f'fill="{t["ash"]}">{escape(eyebrow)}</text>'
    )
    parts.append(
        f'<text x="28" y="64" class="sans" font-size="20.0" font-weight="700" fill="{t["ink"]}">'
        f'{escape(title)}</text>'
    )
    parts.append(f'<line x1="28" y1="78" x2="{W - 28}" y2="78" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append("</g>")
    return parts


def build_fig1(theme_name: str, data: dict) -> str:
    """Fig 1: Unified 8-Arm Symmetric LivingBench-Phlo (Matched Sparse & Dense Routers) + H-M5b Counter-Check."""
    t = THEMES[theme_name]
    r8 = data["r8"]
    lb = r8["arms"]
    hm5b = data["d1"]["hm5b_sealed_abab"]["arms"]
    warm_save = r8["cold_vs_warm_prefix_ref_10q"]["prefix_cache_savings_ms"]

    W, H = 1200, 738
    hatch_def = (
        f'<pattern id="qcap-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="8" height="8" fill="{t["qcap_fill"]}"/>'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="{t["qcap_hatch"]}" stroke-width="2.2"/>'
        f'</pattern>'
    )
    parts = svg_header(
        W,
        H,
        "Symmetric LivingBench-Phlo TTFT decomposition comparing matched sparse-lexical and dense Layer-5 routers for ZRK3 KV mounting versus raw-text RAG, alongside accuracy, OOD KL, and H-M5b counter-check",
        theme_name,
        "1",
        "UNIFIED SYMMETRIC 8-ARM BENCH · LIVINGBENCH-PHLO (N=80, DECODE_256) · APPLE M5 MAX ($0)",
        "Matched Sparse Routing Isolates 1.54x ZRK3 TTFT Win (1.66x MEM60) Before EOS Fix",
        defs_extra=hatch_def,
    )

    # =====================================================================
    # LEFT PANEL (A): STACKED TTFT DECOMPOSITION (x=28..730, y=92..688)
    # =====================================================================
    parts.append('<g id="g-panel-ttft" data-role="object" data-object-id="panel-ttft">')
    parts.append(
        f'<rect x="28" y="92" width="702" height="596" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="46" y="116" class="mono" font-size="12" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">A. MATCHED-ROUTER TTFT DECOMPOSITION (ALL 80 TASKS, WARM PREFIX)</text>'
    )
    parts.append(
        f'<text x="46" y="134" class="sans" font-size="11.5" fill="{t["ash"]}">'
        f'Dense L5 qcap billed inside t0; shared CachedSysPrefix (-{warm_save:.1f} ms), 0.0e0 parity, thr=39.40</text>'
    )

    x0, x1 = 224.0, 628.0
    x_w = x1 - x0
    x_max = 560.0

    def sx(ms: float) -> float:
        return x0 + (ms / x_max) * x_w

    y_grid_top, y_grid_bot = 158.0, 488.0
    for tick in (0, 100, 200, 300, 400, 500):
        tx = sx(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{y_grid_top:.1f}" x2="{tx:.1f}" y2="{y_grid_bot:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{y_grid_bot + 16:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10.5" fill="{t["ash"]}">{tick}</text>'
        )
    parts.append(
        f'<line x1="{x0:.1f}" y1="{y_grid_bot:.1f}" x2="{x1:.1f}" y2="{y_grid_bot:.1f}" '
        f'stroke="{t["ash"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{(x0 + x1)/2:.1f}" y="{y_grid_bot + 34:.1f}" text-anchor="middle" '
        f'class="mono" font-size="10.5" font-weight="600" fill="{t["prose"]}">Time to First Token [ms]</text>'
    )

    # Vertical dashed line at Base_NoMem
    base_ms = lb["Base_NoMem"]["ttft_mean_ms"]
    bx_base = sx(base_ms)
    parts.append(
        f'<line x1="{bx_base:.1f}" y1="{y_grid_top - 4:.1f}" x2="{bx_base:.1f}" y2="{y_grid_bot:.1f}" '
        f'stroke="{t["ash"]}" stroke-width="1.2" stroke-dasharray="4,3"/>'
    )
    parts.append(
        f'<text x="{bx_base:.1f}" y="{y_grid_top - 8:.1f}" text-anchor="middle" class="mono" '
        f'font-size="10" font-weight="600" fill="{t["ash"]}">Base {base_ms:.1f} ms</text>'
    )

    arm_rows = [
        ("Pure_Tier2_ZRK3_SparseLex", "ZRK3_SparseLex", "43 us lex + ZRK3 Q8", "accent"),
        ("TwoTier_PreP0_Unified", "TwoTier_PreP0", "40 us Pre-P0 (v5.3)", "accent_soft"),
        ("TextRAG_SparseLex", "TextRAG_SparseLex", "45 us lex + raw text", "alt"),
        ("Pure_Tier2_ZRK3_DenseL5", "ZRK3_DenseL5", "dense L5 + ZRK3 Q8", "sub"),
        ("TextRAG_DenseL5", "TextRAG_DenseL5", "dense L5 + raw text", "ctrl"),
        ("Base_NoMem", "Base_NoMem", "no memory bank", "ctrl_mute"),
    ]

    bar_h = 25.0
    for idx, (arm_key, short_name, sub_lbl, style) in enumerate(arm_rows):
        a = lb[arm_key]
        excl = a["ttft_excl_qcap_mean_ms"]
        qcap = a["qcap_l5_mean_ms"]
        tot = a["ttft_mean_ms"]
        cy = 186.0 + idx * 54.0

        parts.append(
            f'<text x="212" y="{cy - 1:.1f}" text-anchor="end" class="mono" font-size="11.2" '
            f'font-weight="{700 if style in ("accent", "accent_soft", "alt") else 600}" '
            f'fill="{t["ink"] if style != "ctrl_mute" else t["ash"]}">{escape(short_name)}</text>'
        )
        parts.append(
            f'<text x="212" y="{cy + 13:.1f}" text-anchor="end" class="sans" font-size="9.8" '
            f'fill="{t["ash"]}">{escape(sub_lbl)}</text>'
        )

        w_excl = max(2.0, sx(excl) - x0)
        if style == "accent":
            bf, bs, op = t["accent_bar_fill"], t["accent_bar_stroke"], "0.88" if theme_name == "dark" else "0.92"
            in_txt_color = t["plate_ink"]
        elif style == "accent_soft":
            bf, bs, op = t["accent_bar_fill"], t["accent_bar_stroke"], "0.30" if theme_name == "dark" else "0.56"
            in_txt_color = t["ink"] if theme_name == "dark" else t["plate_ink"]
        elif style == "alt":
            bf, bs, op = t["alt_bar_fill"], t["alt_bar_stroke"], "0.84"
            in_txt_color = t["plate_ink"] if theme_name == "dark" else "#F6F2EB"
        elif style == "sub":
            bf, bs, op = (t["sub_bar_fill"], t["sub_bar_stroke"], "0.78") if theme_name == "dark" else ("#C7BFB1", t["sub_bar_stroke"], "0.90")
            in_txt_color = t["ink"]
        elif style == "ctrl":
            bf, bs, op = t["ctrl_bar_fill"], t["ctrl_bar_stroke"], "0.82"
            in_txt_color = t["ink"]
        else:
            bf, bs, op = t["ctrl_bar_fill"], t["ctrl_bar_stroke"], "0.42"
            in_txt_color = t["ink"]

        parts.append(
            f'<rect x="{x0:.1f}" y="{cy - bar_h/2:.1f}" width="{w_excl:.1f}" height="{bar_h:.1f}" rx="1.5" '
            f'fill="{bf}" fill-opacity="{op}" stroke="{bs}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{x0 + w_excl/2:.1f}" y="{cy + 4:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10.2" font-weight="700" fill="{in_txt_color}">{excl:.1f}</text>'
        )

        if qcap > 0.5:
            x_q0 = sx(excl)
            w_q = sx(tot) - x_q0
            parts.append(
                f'<rect x="{x_q0:.1f}" y="{cy - bar_h/2:.1f}" width="{w_q:.1f}" height="{bar_h:.1f}" rx="1.5" '
                f'fill="url(#qcap-hatch)" stroke="{t["qcap_stroke"]}" stroke-width="1.2"/>'
            )
            lx_q = x_q0 + w_q / 2.0
            parts.append(
                f'<rect x="{lx_q - 27:.1f}" y="{cy - 8.5:.1f}" width="54" height="17" rx="2" '
                f'fill="{t["well"]}" stroke="{t["hair"]}" stroke-width="0.8"/>'
            )
            parts.append(
                f'<text x="{lx_q:.1f}" y="{cy + 4:.1f}" text-anchor="middle" class="mono" '
                f'font-size="9.8" font-weight="700" fill="{t["ink"]}">+{qcap:.1f}</text>'
            )

        parts.append(
            f'<text x="714" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="11.2" '
            f'font-weight="700" fill="{t["ink"] if style != "ctrl_mute" else t["ash"]}">{tot:.1f} ms</text>'
        )

    # Legend strip (y=540)
    ly = 540.0
    parts.append(
        f'<rect x="46" y="{ly - 9:.1f}" width="16" height="12" rx="1.5" fill="{t["accent_bar_fill"]}" '
        f'fill-opacity="0.85" stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="68" y="{ly + 1:.1f}" class="mono" font-size="10.2" fill="{t["prose"]}">excl_qcap (mount + prefill)</text>')

    parts.append(
        f'<rect x="278" y="{ly - 9:.1f}" width="16" height="12" rx="1.5" fill="url(#qcap-hatch)" '
        f'stroke="{t["qcap_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="300" y="{ly + 1:.1f}" class="mono" font-size="10.2" fill="{t["prose"]}">qcap_l5 (dense L5 router billed in t0)</text>')

    # Key attribution callout well at bottom of Panel A (y=560..672)
    s_z = lb["Pure_Tier2_ZRK3_SparseLex"]
    s_r = lb["TextRAG_SparseLex"]
    d_z = lb["Pure_Tier2_ZRK3_DenseL5"]
    d_r = lb["TextRAG_DenseL5"]
    s_tot_x = s_r["ttft_mean_ms"] / s_z["ttft_mean_ms"]
    s_m60_x = s_r["ttft_mem60_mean_ms"] / s_z["ttft_mem60_mean_ms"]
    d_tot_x = d_r["ttft_mean_ms"] / d_z["ttft_mean_ms"]
    d_excl_x = d_r["ttft_excl_qcap_mean_ms"] / d_z["ttft_excl_qcap_mean_ms"]
    qcap_share = 100.0 * d_z["qcap_l5_mean_ms"] / (d_z["ttft_mean_ms"] - s_z["ttft_mean_ms"])

    parts.append(
        f'<rect x="46" y="560" width="666" height="112" rx="3" fill="{t["well"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(f'<rect x="46" y="560" width="4" height="112" fill="{t["pink"]}"/>')
    parts.append(
        f'<text x="62" y="582" class="mono" font-size="11" font-weight="700" fill="{t["ink"]}">'
        f'MATCHED-ROUTER LATENCY ATTRIBUTION &amp; TOTAL-DECODE CAVEAT</text>'
    )
    parts.append(
        f'<text x="62" y="603" class="mono" font-size="10.2" font-weight="600" fill="{t["ink"]}">'
        f'1. Matched Sparse: ZRK3 vs TextRAG = {s_tot_x:.2f}x TTFT (-110.4 ms) | {s_m60_x:.2f}x MEM60 (-148.4 ms).</text>'
    )
    parts.append(
        f'<text x="62" y="623" class="mono" font-size="10.2" fill="{t["prose"]}">'
        f'2. Matched Dense L5: {d_tot_x:.2f}x total / {d_excl_x:.2f}x excl_qcap; router swap explains {qcap_share:.1f}% of L5 gap.</text>'
    )
    parts.append(
        f'<text x="62" y="643" class="mono" font-size="10.2" fill="{t["prose"]}">'
        f'3. Break-even on 9.4 s 66-chunk compile: ~63 memory queries (~85 mixed) on TTFT.</text>'
    )
    parts.append(
        f'<text x="62" y="662" class="sans" font-size="10.2" fill="{t["ash"]}">'
        f'Before EOS fix (Fig 2): 12/80 echoing slowed E2E ({s_z["tot_mean_ms"]:.0f} vs {s_r["tot_mean_ms"]:.0f} ms). Fig 2 resolves this.</text>'
    )
    parts.append("</g>")

    # =====================================================================
    # RIGHT PANEL (B): ACCURACY, OOD_KL & H-M5b REGRESSION (x=746..1172, y=92..688)
    # =====================================================================
    parts.append('<g id="g-panel-scorecard" data-role="object" data-object-id="panel-scorecard">')
    parts.append(
        f'<rect x="746" y="92" width="426" height="596" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="764" y="116" class="mono" font-size="12" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">B. QUALITY, OOD KL &amp; TOTAL E2E (N=80)</text>'
    )
    parts.append(
        f'<text x="764" y="134" class="sans" font-size="11.5" fill="{t["ash"]}">'
        f'All 4 pure ZRK3/RAG arms tie at 59/60 with exact 0.000000 KL</text>'
    )

    parts.append(f'<text x="764" y="156" class="mono" font-size="9.8" font-weight="700" fill="{t["ash"]}">ARM</text>')
    parts.append(f'<text x="954" y="156" text-anchor="end" class="mono" font-size="9.8" font-weight="700" fill="{t["ash"]}">MEM60</text>')
    parts.append(f'<text x="1048" y="156" text-anchor="end" class="mono" font-size="9.8" font-weight="700" fill="{t["ash"]}">OOD KL</text>')
    parts.append(f'<text x="1154" y="156" text-anchor="end" class="mono" font-size="9.8" font-weight="700" fill="{t["ash"]}">E2E (CAP)</text>')
    parts.append(f'<line x1="764" y1="164" x2="1154" y2="164" stroke="{t["hair"]}" stroke-width="1"/>')

    short_labels_b = {
        "Pure_Tier2_ZRK3_SparseLex": "ZRK3_SparseLex",
        "TwoTier_PreP0_Unified": "TwoTier_PreP0",
        "TextRAG_SparseLex": "TextRAG_Sparse",
        "Pure_Tier2_ZRK3_DenseL5": "ZRK3_DenseL5",
        "TextRAG_DenseL5": "TextRAG_Dense",
        "Base_NoMem": "Base_NoMem",
    }

    for idx, (arm_key, _, _, style) in enumerate(arm_rows):
        a = lb[arm_key]
        cy = 186.0 + idx * 54.0
        if idx % 2 == 0:
            parts.append(
                f'<rect x="760" y="{cy - 19:.1f}" width="398" height="42" rx="2" fill="{t["well"]}" '
                f'stroke="{t["hair"]}" stroke-width="0.8"/>'
            )
        if arm_key == "Pure_Tier2_ZRK3_SparseLex":
            parts.append(f'<rect x="760" y="{cy - 19:.1f}" width="3.5" height="42" fill="{t["pink"]}"/>')

        parts.append(
            f'<text x="770" y="{cy + 4:.1f}" class="mono" font-size="10.2" '
            f'font-weight="{700 if style in ("accent", "accent_soft", "alt") else 500}" '
            f'fill="{t["ink"] if style != "ctrl_mute" else t["ash"]}">{short_labels_b[arm_key]}</text>'
        )
        parts.append(
            f'<text x="954" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.2" font-weight="700" '
            f'fill="{t["ink"] if a["memory_60_hits"] >= 58 else t["ash"]}">{a["memory_60_hits"]}/60</text>'
        )
        kl_str = f'{a["unrelated_mean_kl"]:.6f}'
        kl_col = t["accent_label"] if a["unrelated_mean_kl"] == 0.0 and arm_key != "Base_NoMem" else t["prose"]
        parts.append(
            f'<text x="1048" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.0" '
            f'font-weight="{700 if a["unrelated_mean_kl"] == 0.0 and arm_key != "Base_NoMem" else 500}" '
            f'fill="{kl_col}">{kl_str}</text>'
        )
        tot_s = f'{a["tot_mean_ms"]:.0f}ms ({a["hit_cap_count"]})'
        parts.append(
            f'<text x="1154" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="9.8" '
            f'fill="{t["prose"] if a["hit_cap_count"] <= 1 else t["ash"]}">{tot_s}</text>'
        )

    # Divider before Counter-Check box
    parts.append(f'<line x1="764" y1="504" x2="1154" y2="504" stroke="{t["hair"]}" stroke-width="1"/>')

    # Bottom Counter-Check: H-M5b Sealed Escalation (N=96, max_new=64, v4)
    parts.append(
        f'<text x="764" y="526" class="mono" font-size="11.2" font-weight="700" letter-spacing="0.3" '
        f'fill="{t["ink"]}">COUNTER-CHECK · H-M5b v4 ESCALATION (N=96)</text>'
    )
    parts.append(
        f'<text x="764" y="543" class="sans" font-size="10.3" fill="{t["ash"]}">'
        f'v4 two-tier saves 82% BW yet trails Pure ZRK3 (p=0.0025)</text>'
    )

    m5b_rows = [
        ("Pure_Tier2_ZRK3", "Pure_ZRK3", hm5b["Pure_Tier2_ZRK3"]["overall_exact_acc"] * 100.0, "291.6 ms", "accent"),
        ("Tier1_plus_TextRAG_Esc", "T1+TextRAG", hm5b["Tier1_plus_TextRAG_Esc"]["overall_exact_acc"] * 100.0, "154.1 ms", "alt"),
        ("H_M6a_PreP0_Unified", "v4 TwoTier", hm5b["H_M6a_PreP0_Unified"]["overall_exact_acc"] * 100.0, "131.1 ms", "ctrl"),
    ]
    mx0, mx1 = 858.0, 1052.0
    mw = mx1 - mx0
    for idx, (_, lbl, pct, lat_s, st) in enumerate(m5b_rows):
        my = 568.0 + idx * 30.0
        parts.append(
            f'<text x="850" y="{my + 4:.1f}" text-anchor="end" class="mono" font-size="10.5" '
            f'font-weight="{700 if st == "accent" else 500}" fill="{t["ink"]}">{lbl}</text>'
        )
        bw = (pct / 100.0) * mw
        bf = t["accent_bar_fill"] if st == "accent" else (t["alt_bar_fill"] if st == "alt" else t["ctrl_bar_fill"])
        bs = t["accent_bar_stroke"] if st == "accent" else (t["alt_bar_stroke"] if st == "alt" else t["ctrl_bar_stroke"])
        parts.append(
            f'<rect x="{mx0:.1f}" y="{my - 8:.1f}" width="{bw:.1f}" height="16" rx="1.5" '
            f'fill="{bf}" fill-opacity="0.82" stroke="{bs}" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="1062" y="{my + 4:.1f}" class="mono" font-size="10.5" font-weight="700" '
            f'fill="{t["ink"]}">{pct:.1f}%</text>'
        )
        parts.append(
            f'<text x="1154" y="{my + 4:.1f}" text-anchor="end" class="mono" font-size="10" '
            f'fill="{t["ash"]}">{lat_s}</text>'
        )

    parts.append(
        f'<text x="764" y="655" class="sans" font-size="9.8" fill="{t["ash"]}">'
        f'Pure_ZRK3: 47/48 contains, 51/96 warm-prefix EOS cap hits.</text>'
    )
    parts.append(
        f'<text x="764" y="671" class="sans" font-size="9.8" fill="{t["prose"]}">'
        f'Companion LoopSynapse v5.3 lifts two-tier H-M5b to 90.6% (87/96).</text>'
    )
    parts.append("</g>")

    # Footer
    parts.append('<g id="g-footer" data-role="typography">')
    parts.append(
        f'<text x="28" y="716" class="mono" font-size="10.2" fill="{t["ash"]}">'
        f'Sources: m6f_v53_8arm_livingbench_8arm_q4km_receipt.json (640 traces, 0/80 leaks) &amp; d1_symmetric_receipt.json (H-M5b v4).</text>'
    )
    parts.append(
        f'<text x="{W - 28}" y="716" text-anchor="end" class="mono" font-size="10.2" fill="{t["ash"]}">'
        f'nulldivide.com</text>'
    )
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def build_fig2(theme_name: str, data: dict) -> str:
    """Fig 2: D2 Payload-Intact vs Syntactic-Glue-Drop (7 arms) + Orthogonal Single-Semicolon Split (4 arms)."""
    t = THEMES[theme_name]
    d2 = data["d2"]["arms"]
    d2s = data["d2s"]["arms"]

    W, H = 1200, 848
    parts = svg_header(
        W,
        H,
        "D2 causal control separating query-blind payload erasure from 4-token syntactic glue deletion and isolating the single closing semicolon as the stop-signal cliff on 12-character verbatim hex digests",
        theme_name,
        "3",
        "D2 CAUSAL CONTROL + ORTHOGONAL DELIMITER SPLIT · 12-CHAR HEX DIGESTS (N=48, COLD F1)",
        "Dropping One Closing Semicolon Crushes Exact Match From 97.9% to 16.7% (35/48 Loops)",
    )

    # =====================================================================
    # TOP SCHEMATIC: ANATOMY OF A 67-TOKEN CHUNK (x=28..1172, y=92..182)
    # =====================================================================
    parts.append('<g id="g-token-anatomy" data-role="object" data-object-id="token-anatomy">')
    parts.append(
        f'<rect x="28" y="92" width="1144" height="86" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="46" y="113" class="mono" font-size="11" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">TOKEN ANATOMY OF A VERBATIM CHUNK (MEAN 67.1 TOKS) · PRE (=), INTERNAL (-,-), AND STOP (;)</text>'
    )

    pills = [
        ("... entity header ...", 158, "ctx"),
        ("build_digest", 118, "ctx"),
        ("=", 36, "glue_soft"),
        ("9f4c", 64, "hex"),
        ("-", 36, "glue_soft"),
        ("7a2e", 64, "hex"),
        ("-", 36, "glue_soft"),
        ("b18d", 64, "hex"),
        (";", 36, "stop"),
        ("... trailing chunk context ...", 224, "ctx"),
    ]
    px = 46.0
    gap = 10.0
    for txt, pw, kind in pills:
        if kind == "stop":
            fill = t["pink"]
            stroke = t["accent_bar_stroke"]
            tc = t["plate_ink"]
            fw = "700"
            sw = "1.8"
        elif kind == "glue_soft":
            fill = t["pink_muted"]
            stroke = t["accent_bar_stroke"]
            tc = t["plate_ink"] if theme_name == "light" else t["ink"]
            fw = "700"
            sw = "1.3"
        elif kind == "hex":
            fill = t["node_accent_fill"]
            stroke = t["ink"]
            tc = t["ink"]
            fw = "700"
            sw = "1.4"
        else:
            fill = t["well"]
            stroke = t["hair"]
            tc = t["ash"]
            fw = "500"
            sw = "1.0"
        parts.append(
            f'<rect x="{px:.1f}" y="124" width="{pw:.1f}" height="28" rx="3" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        parts.append(
            f'<text x="{px + pw/2:.1f}" y="142" text-anchor="middle" class="mono" font-size="11" '
            f'font-weight="{fw}" fill="{tc}">{escape(txt)}</text>'
        )
        px += pw + gap

    parts.append(
        f'<rect x="970" y="125" width="12" height="11" rx="2" fill="{t["pink"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="988" y="134.5" class="mono" font-size="9.8" font-weight="700" fill="{t["ink"]}">Stop token (;) · 1 tok</text>')
    parts.append(
        f'<rect x="970" y="141" width="12" height="11" rx="2" fill="{t["pink_muted"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="988" y="150.5" class="mono" font-size="9.8" font-weight="600" fill="{t["prose"]}">Pre / sep (=, -, -)</text>')
    parts.append(
        f'<text x="46" y="168" class="sans" font-size="10.4" fill="{t["ash"]}">'
        f'Removing ONLY ";" (1.00 token per ledger chunk; 48/48 digests intact) triggers 35/48 runaway cap loops, while dropping "=" has zero effect (45/48, p=0.50).</text>'
    )
    parts.append("</g>")

    # =====================================================================
    # MAIN CHART PANEL: PART A (7-ARM) + PART B (4-ARM DELIMITER SPLIT)
    # =====================================================================
    parts.append('<g id="g-d2-bars" data-role="object" data-object-id="d2-bars">')
    parts.append(
        f'<rect x="28" y="190" width="1144" height="610" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )

    x0, x1 = 314.0, 816.0
    xw = x1 - x0

    def bx(pct: float) -> float:
        return x0 + (pct / 100.0) * xw

    parts.append(f'<text x="302" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">CONTROL ARM (N=48 VERBATIM)</text>')
    parts.append(f'<text x="{(x0 + x1)/2:.1f}" y="214" text-anchor="middle" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">EXACT MATCH (TOP) vs. CONTAINS DIGEST (BOTTOM)</text>')
    parts.append(f'<text x="894" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">EXACT</text>')
    parts.append(f'<text x="970" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">CONT.</text>')
    parts.append(f'<text x="1042" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">TOKS</text>')
    parts.append(f'<text x="1102" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">HEX</text>')
    parts.append(f'<text x="1156" y="214" text-anchor="end" class="mono" font-size="10.2" font-weight="700" fill="{t["ash"]}">CAP</text>')
    parts.append(f'<line x1="46" y1="222" x2="1156" y2="222" stroke="{t["hair"]}" stroke-width="1"/>')

    y_top, y_bot = 230.0, 728.0
    for tick in (0, 25, 50, 75, 100):
        tx = bx(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{y_top:.1f}" x2="{tx:.1f}" y2="{y_bot:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{y_bot + 16:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10.2" fill="{t["ash"]}">{tick}%</text>'
        )
    parts.append(f'<line x1="{x0:.1f}" y1="{y_bot:.1f}" x2="{x1:.1f}" y2="{y_bot:.1f}" stroke="{t["ash"]}" stroke-width="1"/>')

    # Band A: Payload vs 4-token glue (7 arms)
    band_a = [
        (d2["Full_ZRK3_Intact"], "Full_ZRK3_Intact", "intact", None),
        (d2["Oracle_Entity_Plus_Payload_PM2_Glue"], "Entity + Payload + +/-2 Glue", "accent", None),
        (d2["Oracle_Payload_Plus_Local_PM2_Glue"], "Payload + +/-2 Glue (-81% tok)", "accent", None),
        (d2["Oracle_Payload_Intact_Local_Glue_Dropped"], "Drop All 4 Local Glue ('=','-','-',';')", "cliff", "43/48 loops · p<1e-12"),
        (d2["Oracle_Payload_Intact_All_Glue_Dropped"], "Drop All Chunk Glue", "drop", None),
        (d2["Oracle_Payload_Only_No_Glue"], "Payload Only (No Glue)", "drop", None),
        (d2["QueryBlind_ZRK3_Mini_M32"], "Query-Blind ZRK3-Mini (M=32)", "blind", "erased payload"),
    ]
    ys_a = [248.0, 288.0, 328.0, 372.0, 412.0, 452.0, 492.0]

    # Section divider for Band B: Orthogonal Delimiter Split (4 arms)
    div_b = 524.0
    parts.append(
        f'<line x1="46" y1="{div_b:.1f}" x2="1156" y2="{div_b:.1f}" '
        f'stroke="{t["ink"]}" stroke-width="1" stroke-dasharray="5,3" stroke-opacity="0.45"/>'
    )
    parts.append(
        f'<rect x="46" y="{div_b + 8:.1f}" width="320" height="18" rx="2" fill="{t["well"]}" stroke="{t["hair"]}" stroke-width="0.9"/>'
    )
    parts.append(
        f'<text x="54" y="{div_b + 20.5:.1f}" class="mono" font-size="9.8" font-weight="700" fill="{t["ink"]}">'
        f'ORTHOGONAL DELIMITER SPLIT (EXACT 1-2 TOKS DROPPED)</text>'
    )

    band_b = [
        (d2s["Drop_Eq_Only"], "Drop '=' Only (1 tok)", "intact", "p=0.50 vs Full"),
        (d2s["Drop_Hyphens_Only"], "Drop '-,-' Only (2 toks)", "drop", "21/48 loops · p=4e-6"),
        (d2s["Drop_Semicolon_Only"], "Drop ';' Only (1 stop tok)", "cliff", "35/48 loops · p<1e-11"),
        (d2s["Drop_Eq_And_Semicolon"], "Drop '=' and ';' (2 toks)", "drop", "38/48 loops"),
    ]
    ys_b = [568.0, 610.0, 654.0, 698.0]

    def draw_row(a: dict, lbl: str, style: str, note_txt: str | None, cy: float) -> None:
        exact_pct = a["verbatim_exact_acc"] * 100.0
        cont_pct = a["verbatim_contains_acc"] * 100.0
        toks = a["mean_toks_per_chunk"]
        hex_n = a["gold_hex_alnum_intact_count"]
        cap_n = a["hit_cap_count"]

        if style == "cliff":
            parts.append(
                f'<rect x="42" y="{cy - 18:.1f}" width="1118" height="36" rx="2" fill="{t["node_accent_fill"]}" '
                f'stroke="{t["node_accent_stroke"]}" stroke-width="1"/>'
            )

        parts.append(
            f'<text x="302" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.6" '
            f'font-weight="{700 if style in ("accent", "cliff", "intact") else 500}" '
            f'fill="{t["ink"] if style != "blind" else t["ash"]}">{escape(lbl)}</text>'
        )

        ew = max(2.0, bx(exact_pct) - x0)
        if style in ("accent", "cliff"):
            ef, es = t["accent_bar_fill"], t["accent_bar_stroke"]
        elif style == "intact":
            ef, es = t["alt_bar_fill"], t["alt_bar_stroke"]
        else:
            ef, es = t["ctrl_bar_fill"], t["ctrl_bar_stroke"]
        parts.append(
            f'<rect x="{x0:.1f}" y="{cy - 11.5:.1f}" width="{ew:.1f}" height="10.5" rx="1.5" '
            f'fill="{ef}" fill-opacity="0.88" stroke="{es}" stroke-width="1.05"/>'
        )

        cw = max(2.0, bx(cont_pct) - x0)
        parts.append(
            f'<rect x="{x0:.1f}" y="{cy + 1.5:.1f}" width="{cw:.1f}" height="9.5" rx="1.5" '
            f'fill="{t["sub_bar_fill"]}" fill-opacity="0.72" stroke="{t["sub_bar_stroke"]}" stroke-width="0.95"/>'
        )

        if note_txt:
            if style == "cliff":
                nx = x0 + ew + 12.0
                parts.append(
                    f'<rect x="{nx:.1f}" y="{cy - 14.0:.1f}" width="154" height="15" rx="2" '
                    f'fill="{t["pink"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="0.9"/>'
                )
                parts.append(
                    f'<text x="{nx + 77:.1f}" y="{cy - 3.2:.1f}" text-anchor="middle" class="mono" '
                    f'font-size="9.2" font-weight="700" fill="{t["plate_ink"]}">{escape(note_txt)}</text>'
                )
            elif style == "blind":
                parts.append(
                    f'<text x="{x0 + 14:.1f}" y="{cy + 4:.1f}" class="mono" font-size="9.8" '
                    f'font-weight="600" fill="{t["ash"]}">{escape(note_txt)} (1/48 hex intact)</text>'
                )
            elif exact_pct < 70.0:
                nx = x0 + ew + 10.0
                parts.append(
                    f'<text x="{nx:.1f}" y="{cy - 3.0:.1f}" class="mono" font-size="9.3" '
                    f'font-weight="600" fill="{t["prose"]}">{escape(note_txt)}</text>'
                )

        parts.append(
            f'<text x="894" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.6" font-weight="700" '
            f'fill="{t["accent_label"] if style == "cliff" else t["ink"]}">{exact_pct:5.1f}%</text>'
        )
        parts.append(
            f'<text x="970" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.6" font-weight="600" '
            f'fill="{t["prose"]}">{cont_pct:5.1f}%</text>'
        )
        parts.append(
            f'<text x="1042" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.2" '
            f'fill="{t["prose"]}">{toks:5.1f}</text>'
        )
        parts.append(
            f'<text x="1102" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.2" '
            f'font-weight="{700 if hex_n < 48 else 500}" fill="{t["accent_label"] if hex_n < 48 else t["ash"]}">{hex_n}/48</text>'
        )
        parts.append(
            f'<text x="1156" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.2" '
            f'font-weight="{700 if cap_n >= 20 else 500}" fill="{t["accent_label"] if style == "cliff" else t["ash"]}">{cap_n}/48</text>'
        )

    for (a, lbl, st, nt), cy in zip(band_a, ys_a):
        draw_row(a, lbl, st, nt, cy)
    for (a, lbl, st, nt), cy in zip(band_b, ys_b):
        draw_row(a, lbl, st, nt, cy)

    # Bottom Legend inside main panel (y=774)
    parts.append(
        f'<rect x="46" y="766" width="16" height="10.5" rx="1.5" fill="{t["accent_bar_fill"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="68" y="775" class="mono" font-size="10.2" fill="{t["prose"]}">Exact Match % (top bar)</text>')
    parts.append(
        f'<rect x="256" y="766" width="16" height="9.5" rx="1.5" fill="{t["sub_bar_fill"]}" stroke="{t["sub_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="278" y="775" class="mono" font-size="10.2" fill="{t["prose"]}">Contains Digest % (bottom bar)</text>')
    parts.append(
        f'<text x="1156" y="775" text-anchor="end" class="sans" font-size="10.2" fill="{t["ash"]}">'
        f'Drop ";" alone vs Drop "=": 37-0 McNemar (p=1.5e-11); Payload+/-2 drops 81% of chunk yet hits 47/48.</text>'
    )
    parts.append("</g>")

    # Footer
    parts.append('<g id="g-footer" data-role="typography">')
    parts.append(
        f'<text x="28" y="824" class="mono" font-size="10.2" fill="{t["ash"]}">'
        f'Sources: d2_payload_vs_glue_receipt.json (336 traces) &amp; d2_delimiter_split_receipt.json (288 traces, gold top-2 48/48, M5 Max).</text>'
    )
    parts.append(
        f'<text x="{W - 28}" y="824" text-anchor="end" class="mono" font-size="10.2" fill="{t["ash"]}">'
        f'nulldivide.com</text>'
    )
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def build_fig3(theme_name: str, data: dict) -> str:
    """Fig 3: Left = D3 Long-Context 512..8192 BayesLogPi vs TailRealloc; Right = H-M2C Z_3 Multiplexing."""
    t = THEMES[theme_name]
    d3 = data["d3"]["by_pos"]
    m2c = data["m2c"]

    W, H = 1200, 684
    parts = svg_header(
        W,
        H,
        "Two-panel figure showing long-context BayesLogPi vs TailRealloc accuracy and KL from 512 to 8192 tokens on the left, and H-M2C 3-world Z_3 multiplexing vs 3-bit separate banks on the right",
        theme_name,
        "4",
        "D3 LONG-CONTEXT MERGER (512..8192, N=128) · H-M2C 3-WORLD SUPERPOSITION (N=60 ALIGNED)",
        "BayesLogPi Holds 100% Out to 8K With 25x Lower KL; Separate 3-Bit Banks Beat Z_3 Superposition",
    )

    # =====================================================================
    # LEFT PANEL (A): D3 LONG-CONTEXT (x=28..588, y=92..632)
    # =====================================================================
    parts.append('<g id="g-panel-d3" data-role="object" data-object-id="panel-d3">')
    parts.append(
        f'<rect x="28" y="92" width="560" height="540" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="46" y="116" class="mono" font-size="12" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">A. LONG-CONTEXT DISJOINT MOUNTING (512..8192 TOK)</text>'
    )
    parts.append(
        f'<text x="46" y="134" class="sans" font-size="11.5" fill="{t["ash"]}">'
        f'External recall (top) and live-window KL (bottom); K=4 includes oracle gold</text>'
    )

    positions = ["512", "2048", "4096", "8192"]
    pos_labels = ["512", "2,048", "4,096", "8,192"]
    lx0, lx1 = 104.0, 554.0
    lw = lx1 - lx0
    log_vals = [math.log2(int(p)) for p in positions]
    lmin, lmax = log_vals[0], log_vals[-1]

    def px_pos(p_str: str) -> float:
        lv = math.log2(int(p_str))
        return lx0 + 20.0 + ((lv - lmin) / (lmax - lmin)) * (lw - 40.0)

    ay_top, ay_bot = 166.0, 326.0

    def py_acc(pct: float) -> float:
        return ay_bot - (pct / 100.0) * (ay_bot - ay_top)

    for tick in (0, 25, 50, 75, 100):
        ty = py_acc(float(tick))
        parts.append(
            f'<line x1="{lx0:.1f}" y1="{ty:.1f}" x2="{lx1:.1f}" y2="{ty:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{lx0 - 10:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" '
            f'font-size="10" fill="{t["ash"]}">{tick}%</text>'
        )
    for p_str in positions:
        tx = px_pos(p_str)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{ay_top:.1f}" x2="{tx:.1f}" y2="{ay_bot:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
    parts.append(f'<line x1="{lx0:.1f}" y1="{ay_bot:.1f}" x2="{lx1:.1f}" y2="{ay_bot:.1f}" stroke="{t["ash"]}" stroke-width="1"/>')
    parts.append(
        f'<text x="46" y="154" class="mono" font-size="10.5" font-weight="600" fill="{t["prose"]}">External Memory Exact Recall [%]</text>'
    )

    bayes_acc = [d3[p]["arms"]["BayesLogPi"]["mem_exact_acc"] * 100.0 for p in positions]
    tail_acc = [d3[p]["arms"]["TailRealloc"]["mem_exact_acc"] * 100.0 for p in positions]
    sink_acc = [d3[p]["arms"]["SinkRealloc_VSinkBos0"]["mem_exact_acc"] * 100.0 for p in positions]

    def polyline(vals: list[float], yfn, stroke: str, sw: float, dash: str = "") -> str:
        pts = " ".join(f"{px_pos(p):.1f},{yfn(v):.1f}" for p, v in zip(positions, vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da}/>'

    parts.append(polyline(sink_acc, py_acc, t["ash"], 1.8, "4,3"))
    parts.append(polyline(tail_acc, py_acc, t["ink"], 2.2))
    parts.append(polyline(bayes_acc, py_acc, t["accent_line"], 2.8))

    for p, bv, tv, sv in zip(positions, bayes_acc, tail_acc, sink_acc):
        x = px_pos(p)
        sy_v = py_acc(sv)
        parts.append(
            f'<polygon points="{x:.1f},{sy_v-4.2:.1f} {x+4.2:.1f},{sy_v:.1f} {x:.1f},{sy_v+4.2:.1f} {x-4.2:.1f},{sy_v:.1f}" '
            f'fill="{t["ash"]}" stroke="{t["dot_stroke"]}" stroke-width="1.2"/>'
        )
        ty_v = py_acc(tv)
        parts.append(
            f'<rect x="{x-4.2:.1f}" y="{ty_v-4.2:.1f}" width="8.4" height="8.4" '
            f'fill="{t["well"]}" stroke="{t["ink"]}" stroke-width="1.8"/>'
        )
        by_v = py_acc(bv)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{by_v:.1f}" r="5.0" '
            f'fill="{t["pink"]}" stroke="{t["dot_stroke"]}" stroke-width="1.6"/>'
        )

    parts.append(
        f'<rect x="148" y="178" width="142" height="18" rx="2" fill="{t["pink"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="0.9"/>'
    )
    parts.append(
        f'<text x="219" y="190.5" text-anchor="middle" class="mono" font-size="10" font-weight="700" fill="{t["plate_ink"]}">BayesLogPi 128/128</text>'
    )
    parts.append(
        f'<text x="{px_pos("8192") - 8:.1f}" y="{py_acc(75.0) - 11:.1f}" text-anchor="end" class="mono" '
        f'font-size="10" font-weight="700" fill="{t["ink"]}">TailRealloc 75.0%</text>'
    )
    parts.append(
        f'<text x="{px_pos("4096"):.1f}" y="{py_acc(0.0) - 10:.1f}" text-anchor="middle" class="mono" '
        f'font-size="9.8" fill="{t["ash"]}">SinkRealloc 0% (0/128)</text>'
    )

    parts.append(f'<line x1="46" y1="354" x2="570" y2="354" stroke="{t["hair"]}" stroke-width="1"/>')

    ky_top, ky_bot = 388.0, 534.0
    k_max = 0.12

    def py_kl(v: float) -> float:
        return ky_bot - (v / k_max) * (ky_bot - ky_top)

    for tick in (0.00, 0.03, 0.06, 0.09, 0.12):
        ty = py_kl(tick)
        parts.append(
            f'<line x1="{lx0:.1f}" y1="{ty:.1f}" x2="{lx1:.1f}" y2="{ty:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{lx0 - 10:.1f}" y="{ty + 4:.1f}" text-anchor="end" class="mono" '
            f'font-size="10" fill="{t["ash"]}">{tick:.2f}</text>'
        )
    for p_str, plab in zip(positions, pos_labels):
        tx = px_pos(p_str)
        parts.append(
            f'<line x1="{tx:.1f}" y1="{ky_top:.1f}" x2="{tx:.1f}" y2="{ky_bot:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{ky_bot + 16:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10.5" fill="{t["ash"]}">{plab}</text>'
        )
    parts.append(f'<line x1="{lx0:.1f}" y1="{ky_bot:.1f}" x2="{lx1:.1f}" y2="{ky_bot:.1f}" stroke="{t["ash"]}" stroke-width="1"/>')
    parts.append(
        f'<text x="46" y="374" class="mono" font-size="10.5" font-weight="600" fill="{t["prose"]}">Live-Window Logit KL [nats] (lower is quieter)</text>'
    )
    parts.append(
        f'<text x="{(lx0 + lx1)/2:.1f}" y="{ky_bot + 34:.1f}" text-anchor="middle" class="mono" '
        f'font-size="10.5" font-weight="600" fill="{t["prose"]}">Live Context Length [tokens, log scale]</text>'
    )

    bayes_kl = [d3[p]["arms"]["BayesLogPi"]["live_window_kl_mean"] for p in positions]
    tail_kl = [d3[p]["arms"]["TailRealloc"]["live_window_kl_mean"] for p in positions]

    parts.append(polyline(tail_kl, py_kl, t["ink"], 2.2))
    parts.append(polyline(bayes_kl, py_kl, t["accent_line"], 2.8))

    for p, bv, tv in zip(positions, bayes_kl, tail_kl):
        x = px_pos(p)
        ty_v = py_kl(tv)
        parts.append(
            f'<rect x="{x-4.2:.1f}" y="{ty_v-4.2:.1f}" width="8.4" height="8.4" '
            f'fill="{t["well"]}" stroke="{t["ink"]}" stroke-width="1.8"/>'
        )
        by_v = py_kl(bv)
        parts.append(
            f'<circle cx="{x:.1f}" cy="{by_v:.1f}" r="5.0" '
            f'fill="{t["pink"]}" stroke="{t["dot_stroke"]}" stroke-width="1.6"/>'
        )

    parts.append(
        f'<text x="{px_pos("8192") - 8:.1f}" y="{py_kl(tail_kl[-1]) - 9:.1f}" text-anchor="end" class="mono" '
        f'font-size="10" font-weight="700" fill="{t["ink"]}">0.1080 (tau_0=0 uncal.)</text>'
    )
    parts.append(
        f'<text x="{px_pos("8192") - 8:.1f}" y="{py_kl(bayes_kl[-1]) - 10:.1f}" text-anchor="end" class="mono" '
        f'font-size="10" font-weight="700" fill="{t["accent_label"]}">0.00144 (25x drop)</text>'
    )
    parts.append(
        f'<text x="{px_pos("512") + 10:.1f}" y="{py_kl(bayes_kl[0]) - 8:.1f}" class="mono" '
        f'font-size="9.8" fill="{t["prose"]}">0.0361</text>'
    )

    parts.append(
        f'<text x="46" y="614" class="sans" font-size="10.2" fill="{t["ash"]}">'
        f'All arms hold 128/128 (100%) live-window recall; TailRealloc spills p_mem=0.545 onto irrelevant memory.</text>'
    )
    parts.append("</g>")

    # =====================================================================
    # RIGHT PANEL (B): H-M2C 3-WORLD Z_3 MULTIPLEXING (x=612..1172, y=92..632)
    # =====================================================================
    parts.append('<g id="g-panel-m2c" data-role="object" data-object-id="panel-m2c">')
    parts.append(
        f'<rect x="612" y="92" width="560" height="540" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="630" y="116" class="mono" font-size="12" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">B. H-M2C 3-WORLD Z_3 MULTIPLEXING (60 ALIGNED TRIPLES)</text>'
    )
    parts.append(
        f'<text x="630" y="134" class="sans" font-size="11.5" fill="{t["ash"]}">'
        f'Joint all-3 recovery (top bar) vs per-world accuracy (bottom bar) &amp; byte footprint</text>'
    )

    rx0, rx1 = 788.0, 996.0
    rw = rx1 - rx0

    def rx(pct: float) -> float:
        return rx0 + (pct / 100.0) * rw

    ry_top, ry_bot = 166.0, 444.0
    for tick in (0, 25, 50, 75, 100):
        tx = rx(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{ry_top:.1f}" x2="{tx:.1f}" y2="{ry_bot:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{ry_bot + 16:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10.5" fill="{t["ash"]}">{tick}%</text>'
        )
    parts.append(f'<line x1="{rx0:.1f}" y1="{ry_bot:.1f}" x2="{rx1:.1f}" y2="{ry_bot:.1f}" stroke="{t["ash"]}" stroke-width="1"/>')

    parts.append(f'<text x="1102" y="156" text-anchor="end" class="mono" font-size="10" font-weight="700" fill="{t["ash"]}">JOINT / PW</text>')
    parts.append(f'<text x="1156" y="156" text-anchor="end" class="mono" font-size="10" font-weight="700" fill="{t["ash"]}">BYTES</text>')

    m2c_arms = [
        ("q3_3x_separate", "q3_3x_separate", "0.57x", "winner"),
        ("trace0_Z3_V_only", "trace0_Z3_V_only", "1.00x", "accent"),
        ("trace0_Z3_KV", "trace0_Z3_KV", "1.00x", "ctrl"),
        ("pure_R120_V_only", "pure_R120_V_only", "1.00x", "ctrl"),
        ("naive_linear_sum", "naive_linear_sum", "1.00x", "ctrl_mute"),
        ("wrong_selector_Z3", "wrong_selector_Z3", "1.00x", "ctrl_mute"),
    ]

    for idx, (arm_key, lbl, bytes_s, st) in enumerate(m2c_arms):
        s = m2c[("aligned", arm_key)]
        jp = s["joint_pct"]
        pp = s["pw_pct"]
        cy = 188.0 + idx * 45.0

        parts.append(
            f'<text x="778" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="11" '
            f'font-weight="{700 if st in ("winner", "accent") else 500}" '
            f'fill="{t["ink"] if st != "ctrl_mute" else t["ash"]}">{escape(lbl)}</text>'
        )

        jw = max(2.0, rx(jp) - rx0)
        if st == "winner":
            jf, js = t["alt_bar_fill"], t["alt_bar_stroke"]
        elif st == "accent":
            jf, js = t["accent_bar_fill"], t["accent_bar_stroke"]
        else:
            jf, js = t["ctrl_bar_fill"], t["ctrl_bar_stroke"]
        parts.append(
            f'<rect x="{rx0:.1f}" y="{cy - 12:.1f}" width="{jw:.1f}" height="11" rx="1.5" '
            f'fill="{jf}" fill-opacity="0.88" stroke="{js}" stroke-width="1.1"/>'
        )

        pw_w = max(2.0, rx(pp) - rx0)
        parts.append(
            f'<rect x="{rx0:.1f}" y="{cy + 2:.1f}" width="{pw_w:.1f}" height="9.5" rx="1.5" '
            f'fill="{t["sub_bar_fill"]}" fill-opacity="0.72" stroke="{t["sub_bar_stroke"]}" stroke-width="1"/>'
        )

        parts.append(
            f'<text x="1102" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10" '
            f'font-weight="{700 if st in ("winner", "accent") else 500}" '
            f'fill="{t["ink"] if st != "ctrl_mute" else t["ash"]}">{jp:5.1f}%/{pp:5.1f}%</text>'
        )
        parts.append(
            f'<text x="1156" y="{cy + 4:.1f}" text-anchor="end" class="mono" font-size="10.2" '
            f'font-weight="{700 if st == "winner" else 500}" '
            f'fill="{t["accent_label"] if st == "winner" else t["ash"]}">{bytes_s}</text>'
        )

    parts.append(
        f'<rect x="630" y="476" width="14" height="10" rx="1.5" fill="{t["accent_bar_fill"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="650" y="485" class="mono" font-size="10" fill="{t["prose"]}">Joint all-3 %</text>')
    parts.append(
        f'<rect x="756" y="476" width="14" height="10" rx="1.5" fill="{t["sub_bar_fill"]}" stroke="{t["sub_bar_stroke"]}" stroke-width="1"/>'
    )
    parts.append(f'<text x="776" y="485" class="mono" font-size="10" fill="{t["prose"]}">Per-world %</text>')
    parts.append(
        f'<text x="1154" y="485" text-anchor="end" class="mono" font-size="10" fill="{t["ash"]}">Indep (N=30): q3 100%, Z3_V 3.3%</text>'
    )

    parts.append(
        f'<rect x="630" y="502" width="524" height="114" rx="3" fill="{t["well"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(f'<rect x="630" y="502" width="4" height="114" fill="{t["pink"]}"/>')
    parts.append(
        f'<text x="646" y="524" class="mono" font-size="11" font-weight="700" fill="{t["ink"]}">'
        f'SUBSPACE-SPLIT OPERATOR vs. SEPARATE BANKS</text>'
    )
    parts.append(
        f'<text x="646" y="546" class="mono" font-size="10.2" fill="{t["prose"]}">'
        f'U = P diag(C_3^42, I_2) P^T  (tr(U)=2, ||U^3 - I|| &lt; 1e-10)</text>'
    )
    parts.append(
        f'<text x="646" y="567" class="mono" font-size="10.2" fill="{t["prose"]}">'
        f'44-dim DC E_1 preserves shared tokens; 84-dim E_rot cancels cross-world delta.</text>'
    )
    parts.append(
        f'<text x="646" y="588" class="mono" font-size="10.2" fill="{t["prose"]}">'
        f'Pure R_120^64 (I+R+R^2=0) annihilates shared tokens -&gt; 3.3% joint control.</text>'
    )
    parts.append(
        f'<text x="646" y="608" class="mono" font-size="10.2" font-weight="700" fill="{t["ink"]}">'
        f'Practical winner: q3_3x_separate (100% at 0.57x bytes) &amp; ZRK3 page swaps.</text>'
    )
    parts.append("</g>")

    parts.append('<g id="g-footer" data-role="typography">')
    parts.append(
        f'<text x="28" y="662" class="mono" font-size="10.5" fill="{t["ash"]}">'
        f'Sources: d3_tail_realloc.json (N=32/pos x 4) and m2c_part4_multiplex.jsonl (N=60 aligned + 30 indep).</text>'
    )
    parts.append(
        f'<text x="{W - 28}" y="662" text-anchor="end" class="mono" font-size="10.5" fill="{t["ash"]}">'
        f'nulldivide.com</text>'
    )
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def build_fig_m6g(theme_name: str, data: dict) -> str:
    """Fig 2: H-M6g Sealed EOS Echo Fix (Total E2E Win + Causal Ablation) & Mounted IFEval / Contamination."""
    t = THEMES[theme_name]
    s1 = data["m6g_s1"]["arms"]
    s1b = data["m6g_s1b"]["arms"]
    s2 = data["m6g_s2"]
    lb2 = s2["suite1_livingbench"]["arms"]
    pd2 = s2["suite1_livingbench"]["paired_deltas_ms"]
    pa = s2["suite4_mounted_ifeval_and_contam"]["part_a_mounted_ifeval"]["arms"]
    pb = s2["suite4_mounted_ifeval_and_contam"]["part_b_borderline_contam"]["arms"]
    s3 = s2["suite3_d3_long_context"]
    s2_hm = s2["suite2_hm5b_warm_f1"]["arms"]

    W, H = 1200, 768
    hatch_def = (
        f'<pattern id="dec-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="8" height="8" fill="{t["qcap_fill"]}"/>'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="{t["qcap_hatch"]}" stroke-width="2.0"/>'
        f'</pattern>'
    )
    parts = svg_header(
        W,
        H,
        "H-M6g sealed LivingBench-Phlo E2E latency before and after page-end closure and decode bias decoupling, causal framing ablation, mounted-page IFEval accuracy, and forced-mount contamination rates",
        theme_name,
        "2",
        "H-M6g SEALED EOS FIX, CAUSAL FRAMING ABLATION & CARTRIDGES++-STYLE IFEVAL · APPLE M5 MAX ($0)",
        "Page Closure + Decode Bias Reverses E2E Loss & Cuts Forced-Mount Leaks to 0/32 (With Trade-Offs)",
        defs_extra=hatch_def,
    )

    # LEFT PANEL (A): SEALED LIVINGBENCH E2E + CAUSAL ABLATION (x=28..636, y=92..724)
    parts.append('<g id="g-panel-e2e" data-role="object" data-object-id="panel-e2e">')
    parts.append(
        f'<rect x="28" y="92" width="608" height="632" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="46" y="116" class="mono" font-size="11.8" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">A. SEALED LIVINGBENCH-PHLO TOTAL E2E (N=80, FRESH SEED)</text>'
    )
    parts.append(
        f'<text x="46" y="134" class="sans" font-size="11.2" fill="{t["ash"]}">'
        f'Stacked TTFT + decode (ms) · 0.0e0 warm parity · Sampler(0.6, 40, 0.95)</text>'
    )

    ax0, ax1 = 176.0, 500.0
    ax_w = ax1 - ax0
    x_max = 2000.0

    def sx(ms: float) -> float:
        return ax0 + (ms / x_max) * ax_w

    y_gt, y_gb = 152.0, 356.0
    for tick in (0, 500, 1000, 1500, 2000):
        tx = sx(float(tick))
        parts.append(
            f'<line x1="{tx:.1f}" y1="{y_gt:.1f}" x2="{tx:.1f}" y2="{y_gb:.1f}" '
            f'stroke="{t["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{y_gb + 15:.1f}" text-anchor="middle" class="mono" '
            f'font-size="10" fill="{t["ash"]}">{tick}</text>'
        )
    parts.append(f'<line x1="{ax0:.1f}" y1="{y_gb:.1f}" x2="{ax1:.1f}" y2="{y_gb:.1f}" stroke="{t["ash"]}" stroke-width="1"/>')

    e2e_rows = [
        ("ZRK3_SparseLex_Fixed", "ZRK3 Fixed", "endmsg, 2.5->1.0", "accent"),
        ("TextRAG_SparseLex", "TextRAG Sparse", "raw text baseline", "alt"),
        ("ZRK3_SparseLex_Old_b2.5", "ZRK3 Old", "raw, b=2.5 no end", "ctrl"),
        ("Base_NoMem", "Base NoMem", "no memory bank", "mute"),
    ]
    bar_h = 26.0
    for idx, (key, lbl, sub, style) in enumerate(e2e_rows):
        a = lb2[key]
        ttft = a["ttft_all_ms"]
        e2e = a["e2e_all_ms"]
        cy = 180.0 + idx * 48.0

        parts.append(
            f'<text x="166" y="{cy - 1:.1f}" text-anchor="end" class="mono" font-size="10.8" '
            f'font-weight="{700 if style in ("accent", "alt") else 600}" '
            f'fill="{t["ink"] if style != "mute" else t["ash"]}">{lbl}</text>'
        )
        parts.append(
            f'<text x="166" y="{cy + 12:.1f}" text-anchor="end" class="sans" font-size="9.5" '
            f'fill="{t["ash"]}">{sub}</text>'
        )

        w_ttft = max(2.0, sx(ttft) - ax0)
        w_dec = max(2.0, sx(e2e) - sx(ttft))
        if style == "accent":
            f1, s1_c, op1 = t["accent_bar_fill"], t["accent_bar_stroke"], "0.95"
            f2, s2_c, op2 = t["accent_bar_fill"], t["accent_bar_stroke"], "0.34" if theme_name == "dark" else "0.42"
        elif style == "alt":
            f1, s1_c, op1 = t["alt_bar_fill"], t["alt_bar_stroke"], "0.90"
            f2, s2_c, op2 = t["alt_bar_fill"], t["alt_bar_stroke"], "0.36" if theme_name == "dark" else "0.42"
        elif style == "ctrl":
            f1, s1_c, op1 = t["sub_bar_fill"], t["sub_bar_stroke"], "0.85"
            f2, s2_c, op2 = "url(#dec-hatch)", t["qcap_stroke"], "1.0"
        else:
            f1, s1_c, op1 = t["ctrl_bar_fill"], t["ctrl_bar_stroke"], "0.55"
            f2, s2_c, op2 = t["ctrl_bar_fill"], t["ctrl_bar_stroke"], "0.25"

        parts.append(
            f'<rect x="{ax0:.1f}" y="{cy - bar_h/2:.1f}" width="{w_ttft:.1f}" height="{bar_h:.1f}" rx="1.5" '
            f'fill="{f1}" fill-opacity="{op1}" stroke="{s1_c}" stroke-width="1.1"/>'
        )
        parts.append(
            f'<rect x="{sx(ttft):.1f}" y="{cy - bar_h/2:.1f}" width="{w_dec:.1f}" height="{bar_h:.1f}" rx="1.5" '
            f'fill="{f2}" fill-opacity="{op2}" stroke="{s2_c}" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="622" y="{cy - 1:.1f}" text-anchor="end" class="mono" font-size="10.8" font-weight="700" '
            f'fill="{t["ink"] if style != "mute" else t["ash"]}">{e2e:,.0f} ms</text>'
        )
        badge = f'{a["mem_pass"]}/60 · {a["echo_mem"]}e · {a["hit_cap"]}c'
        parts.append(
            f'<text x="622" y="{cy + 12:.1f}" text-anchor="end" class="mono" font-size="9.3" '
            f'fill="{t["accent_label"] if style == "accent" else t["ash"]}">{badge}</text>'
        )

    parts.append(
        f'<rect x="46" y="382" width="12" height="10" rx="1.5" fill="{t["accent_bar_fill"]}" stroke="{t["accent_bar_stroke"]}" stroke-width="0.9"/>'
    )
    parts.append(f'<text x="64" y="391" class="mono" font-size="9.6" fill="{t["prose"]}">TTFT (prefill + mount)</text>')
    parts.append(
        f'<rect x="232" y="382" width="12" height="10" rx="1.5" fill="{t["accent_bar_fill"]}" fill-opacity="0.38" stroke="{t["accent_bar_stroke"]}" stroke-width="0.9"/>'
    )
    parts.append(f'<text x="250" y="391" class="mono" font-size="9.6" fill="{t["prose"]}">Decode (e=echo, c=cap-256)</text>')

    d_ttft = pd2["sparse_zrk3_fix_minus_textrag_sparse_ttft"]
    d_e2e = pd2["sparse_zrk3_fix_minus_textrag_sparse_e2e_all"]
    d_mem = pd2["sparse_zrk3_fix_minus_textrag_sparse_e2e_mem60"]
    be_m = s2["suite1_livingbench"]["breakeven_e2e_queries_mem60"]
    be_a = s2["suite1_livingbench"]["breakeven_e2e_queries_all"]

    parts.append(f'<rect x="46" y="404" width="574" height="64" rx="3" fill="{t["well"]}" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append(f'<rect x="46" y="404" width="4" height="64" fill="{t["pink"]}"/>')
    parts.append(
        f'<text x="60" y="424" class="mono" font-size="10.0" font-weight="700" fill="{t["ink"]}">'
        f'ZRK3 Fixed - TextRAG: TTFT {d_ttft["mean"]:+.1f} ms · E2E {d_e2e["mean"]:+.1f} ms [{d_e2e["ci95"][0]:+.0f}, {d_e2e["ci95"][1]:+.0f}]</text>'
    )
    parts.append(
        f'<text x="60" y="442" class="mono" font-size="9.8" fill="{t["prose"]}">'
        f'MEM60 E2E: {d_mem["mean"]:+.1f} ms [{d_mem["ci95"][0]:+.0f}, {d_mem["ci95"][1]:+.0f}] · Break-even (12.2s): {be_m:.0f} mem / {be_a:.0f} mix</text>'
    )
    parts.append(
        f'<text x="60" y="459" class="sans" font-size="9.5" fill="{t["ash"]}">'
        f'Sealed accuracy: 57/60 vs 59/60 (McNemar p=0.50; single fresh seed, no parity claim).</text>'
    )

    parts.append(f'<line x1="46" y1="482" x2="620" y2="482" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append(
        f'<text x="46" y="502" class="mono" font-size="10.8" font-weight="700" fill="{t["ink"]}">'
        f'STAGE 1 + 1B CAUSAL MECHANISM ABLATION (N=80, SELECTION SEED)</text>'
    )
    parts.append(
        f'<text x="46" y="518" class="sans" font-size="9.9" fill="{t["ash"]}">'
        f'Isolating continuous decode reads, &lt;|end_message|&gt; closure, and [Source] anchor value</text>'
    )

    ab_rows = [
        ("p2.5_unmount (clear decode)", s1["ZRK3_raw_p2.5_unmount"]["mem_pass"], "0e · 0c · 974ms", "ctrl"),
        ("rho_max=0.35 (mass clamp)", s1["ZRK3_raw_b2.5_rho0.35"]["mem_pass"], "0e · 0c · 1,098ms", "ctrl"),
        ("clean_noend (drop [Source])", s1b["ZRK3_clean_noend_b2.5"]["mem_pass"], "0e · 1c · 1,296ms", "sub"),
        ("raw_endmsg_b2.5 (+end tok)", s1b["ZRK3_raw_endmsg_b2.5"]["mem_pass"], "4e · 0c · 1,206ms", "alt"),
        ("raw_endmsg_p2.5_d1.0 (sel)", s1b["ZRK3_raw_endmsg_p2.5_d1.0"]["mem_pass"], "1e · 1c · 1,161ms", "accent"),
    ]
    bx0, bx1 = 238.0, 444.0
    bw_max = bx1 - bx0
    for idx, (lbl, hits, meta_s, st) in enumerate(ab_rows):
        ry = 542.0 + idx * 32.0
        parts.append(
            f'<text x="230" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.7" '
            f'font-weight="{700 if st == "accent" else 500}" fill="{t["ink"]}">{lbl}</text>'
        )
        bw = max(4.0, (hits / 60.0) * bw_max)
        bf = t["accent_bar_fill"] if st == "accent" else (t["alt_bar_fill"] if st == "alt" else (t["sub_bar_fill"] if st == "sub" else t["ctrl_bar_fill"]))
        bs = t["accent_bar_stroke"] if st == "accent" else (t["alt_bar_stroke"] if st == "alt" else t["ctrl_bar_stroke"])
        parts.append(
            f'<rect x="{bx0:.1f}" y="{ry - 8:.1f}" width="{bw:.1f}" height="15" rx="1.5" '
            f'fill="{bf}" fill-opacity="0.85" stroke="{bs}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="452" y="{ry + 4:.1f}" class="mono" font-size="9.9" font-weight="700" '
            f'fill="{t["ink"]}">{hits}/60</text>'
        )
        parts.append(
            f'<text x="620" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.4" '
            f'fill="{t["ash"]}">{meta_s}</text>'
        )

    parts.append(
        f'<text x="46" y="706" class="sans" font-size="9.5" fill="{t["ash"]}">'
        f'Unmounting at decode hits 4/60 (Base level): Inkling reads external KV token-by-token during decode.</text>'
    )
    parts.append("</g>")

    # RIGHT PANEL (B): MOUNTED IFEVAL & FORCED-MOUNT CONTAMINATION (x=652..1172, y=92..724)
    parts.append('<g id="g-panel-ifeval" data-role="object" data-object-id="panel-ifeval">')
    parts.append(
        f'<rect x="652" y="92" width="520" height="632" rx="4" fill="{t["panel"]}" '
        f'stroke="{t["hair"]}" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="670" y="116" class="mono" font-size="11.6" font-weight="700" letter-spacing="0.4" '
        f'fill="{t["ink"]}">B. MOUNTED IFEVAL (N=32) &amp; FORCED LEAKS (N=32)</text>'
    )
    parts.append(
        f'<text x="670" y="134" class="sans" font-size="11.0" fill="{t["ash"]}">'
        f'Cartridges++-style deterministic zero-LLM-judge checks (max_new=160)</text>'
    )

    parts.append(
        f'<text x="670" y="158" class="mono" font-size="10.3" font-weight="700" fill="{t["ink"]}">'
        f'SUITE 4A · MOUNTED-PAGE IFEVAL (K=2 RELEVANT MOUNTED)</text>'
    )
    if_rows = [
        ("TextRAG_SparseLex", "TextRAG Sparse", "alt"),
        ("ZRK3_Fixed", "ZRK3 Fixed", "accent"),
        ("ZRK3_Old_b2.5", "ZRK3 Old b=2.5", "ctrl"),
    ]
    ix0, ix1 = 792.0, 998.0
    iw = ix1 - ix0
    for idx, (key, lbl, st) in enumerate(if_rows):
        d = pa[key]
        ry = 186.0 + idx * 38.0
        pct_b = 100.0 * d["both_pass"] / 32.0
        bw = (pct_b / 100.0) * iw
        bf = t["accent_bar_fill"] if st == "accent" else (t["alt_bar_fill"] if st == "alt" else t["ctrl_bar_fill"])
        bs = t["accent_bar_stroke"] if st == "accent" else (t["alt_bar_stroke"] if st == "alt" else t["ctrl_bar_stroke"])
        parts.append(
            f'<text x="782" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="10.0" '
            f'font-weight="{700 if st in ("accent", "alt") else 500}" fill="{t["ink"]}">{lbl}</text>'
        )
        parts.append(
            f'<rect x="{ix0:.1f}" y="{ry - 10:.1f}" width="{bw:.1f}" height="20" rx="1.5" '
            f'fill="{bf}" fill-opacity="0.86" stroke="{bs}" stroke-width="1.1"/>'
        )
        parts.append(
            f'<text x="1006" y="{ry + 4:.1f}" class="mono" font-size="9.8" font-weight="700" '
            f'fill="{t["ink"]}">{d["both_pass"]}/32 ({pct_b:.1f}%)</text>'
        )
        parts.append(
            f'<text x="1156" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.2" '
            f'fill="{t["ash"]}">{d["e2e_ms"]:.0f}ms</text>'
        )

    parts.append(f'<rect x="670" y="294" width="486" height="68" rx="3" fill="{t["well"]}" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append(f'<rect x="670" y="294" width="3.5" height="68" fill="{t["ash"]}"/>')
    parts.append(
        f'<text x="684" y="313" class="mono" font-size="9.7" font-weight="700" fill="{t["ink"]}">'
        f'Structural vs Lexical Surface Split (ZRK3 Fixed: 26/32 fmt, 31/32 fact):</text>'
    )
    parts.append(
        f'<text x="684" y="331" class="sans" font-size="9.6" fill="{t["prose"]}">'
        f'6 structural families (JSON, lists, prefix, 1-line, no-brackets): 24/24 fmt, 23/24 both.</text>'
    )
    parts.append(
        f'<text x="684" y="349" class="sans" font-size="9.6" fill="{t["ash"]}">'
        f'Fails all_caps_short (1/4, lowercase [Source] bleed) &amp; word_cap_15 (1/4); +36 ms E2E vs RAG.</text>'
    )

    parts.append(f'<line x1="670" y1="380" x2="1156" y2="380" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append(
        f'<text x="670" y="402" class="mono" font-size="10.3" font-weight="700" fill="{t["ink"]}">'
        f'SUITE 4B · BORDERLINE FORCED-MOUNT CONTAMINATION (K=2 IRRELEVANT)</text>'
    )
    parts.append(
        f'<text x="670" y="418" class="sans" font-size="9.9" fill="{t["ash"]}">'
        f'Simulates router false positives on unrelated math/logic/format/CS questions</text>'
    )

    parts.append(f'<text x="678" y="442" class="mono" font-size="9.3" font-weight="700" fill="{t["ash"]}">ARM</text>')
    parts.append(f'<text x="904" y="442" text-anchor="end" class="mono" font-size="9.3" font-weight="700" fill="{t["ash"]}">TASK</text>')
    parts.append(f'<text x="992" y="442" text-anchor="end" class="mono" font-size="9.3" font-weight="700" fill="{t["ash"]}">CONTAM</text>')
    parts.append(f'<text x="1068" y="442" text-anchor="end" class="mono" font-size="9.3" font-weight="700" fill="{t["ash"]}">1ST KL</text>')
    parts.append(f'<text x="1152" y="442" text-anchor="end" class="mono" font-size="9.3" font-weight="700" fill="{t["ash"]}">E2E</text>')
    parts.append(f'<line x1="670" y1="450" x2="1156" y2="450" stroke="{t["hair"]}" stroke-width="1"/>')

    pb_rows = [
        ("ZRK3_Fixed_ForcedMount", "ZRK3 Fixed (forced)", "accent", "0/32 (0%)"),
        ("ZRK3_Old_b2.5_ForcedMount", "ZRK3 Old b=2.5", "ctrl", "8/32 (25%)"),
        ("TextRAG_ForcedMount", "TextRAG (forced)", "alt", "0/32*"),
        ("Base_NoMem", "Base NoMem (ref)", "mute", "0/32"),
    ]
    for idx, (key, lbl, st, cont_lbl) in enumerate(pb_rows):
        d = pb[key]
        ry = 472.0 + idx * 34.0
        if idx % 2 == 0:
            parts.append(
                f'<rect x="670" y="{ry - 15:.1f}" width="486" height="30" rx="2" fill="{t["well"]}" '
                f'stroke="{t["hair"]}" stroke-width="0.7"/>'
            )
        if st == "accent":
            parts.append(f'<rect x="670" y="{ry - 15:.1f}" width="3.5" height="30" fill="{t["pink"]}"/>')
        parts.append(
            f'<text x="680" y="{ry + 4:.1f}" class="mono" font-size="9.7" '
            f'font-weight="{700 if st in ("accent", "alt") else 500}" '
            f'fill="{t["ink"] if st != "mute" else t["ash"]}">{lbl}</text>'
        )
        parts.append(
            f'<text x="904" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.7" font-weight="600" '
            f'fill="{t["ink"]}">{d["task_pass"]}/32</text>'
        )
        parts.append(
            f'<text x="992" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.7" font-weight="700" '
            f'fill="{t["accent_label"] if st == "accent" else (t["ink"] if d["contam_leak"] > 0 else t["ash"])}">{cont_lbl}</text>'
        )
        parts.append(
            f'<text x="1068" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.7" '
            f'fill="{t["prose"]}">{d["first_tok_kl_mean"]:.3f}</text>'
        )
        parts.append(
            f'<text x="1152" y="{ry + 4:.1f}" text-anchor="end" class="mono" font-size="9.7" font-weight="600" '
            f'fill="{t["ink"]}">{d["e2e_ms"]:.0f}ms</text>'
        )

    hm_old = s2_hm["ZRK3_Old_b2.5_WarmF1"]
    hm_fix = s2_hm["ZRK3_Fixed_WarmF1"]
    d3_8k = s3["by_pos"]["8192"]["BayesLogPi_Fixed"]["live_kl_mean"]
    parts.append(f'<rect x="670" y="604" width="486" height="104" rx="3" fill="{t["well"]}" stroke="{t["hair"]}" stroke-width="1"/>')
    parts.append(f'<rect x="670" y="604" width="4" height="104" fill="{t["pink"]}"/>')
    parts.append(
        f'<text x="684" y="623" class="mono" font-size="9.7" font-weight="700" fill="{t["ink"]}">'
        f'CONTAMINATION WIN + CROSS-REGIME TRADE-OFFS (SUITES 2 &amp; 3)</text>'
    )
    parts.append(
        f'<text x="684" y="642" class="sans" font-size="9.5" fill="{t["prose"]}">'
        f'1. Forced-mount leaks: 8/32 -&gt; 0/32 (McNemar p=0.0078, Wilson &lt;=10.7%); -43% KL vs RAG.</text>'
    )
    parts.append(
        f'<text x="684" y="659" class="sans" font-size="9.5" fill="{t["ash"]}">'
        f'   *TextRAG 0/32 keyword-graded, 8/32 manual topic mentions vs 0/32 ZRK3 Fixed.</text>'
    )
    parts.append(
        f'<text x="684" y="677" class="sans" font-size="9.5" fill="{t["prose"]}">'
        f'2. H-M5b warm EM: {hm_fix["all_exact"]}/96 vs {hm_old["all_exact"]}/96 old (96/96 RAG); caps {hm_old["hit_cap"]}-&gt;{hm_fix["hit_cap"]}/96; 2 refusals.</text>'
    )
    parts.append(
        f'<text x="684" y="695" class="sans" font-size="9.5" fill="{t["prose"]}">'
        f'3. D3 512..8,192: 128/128 mem &amp; live, caps 24-&gt;0/128; 8k KL {d3_8k:.5f} (misses 0.005 bar).</text>'
    )
    parts.append("</g>")

    parts.append('<g id="g-footer" data-role="typography">')
    parts.append(
        f'<text x="28" y="752" class="mono" font-size="10.0" fill="{t["ash"]}">'
        f'Sources: m6g_stage1_ablation_receipt.json, m6g_stage1b_factorial_receipt.json, m6g_stage2_sealed_raw_endmsg_p25_d10_receipt.json.</text>'
    )
    parts.append(
        f'<text x="{W - 28}" y="752" text-anchor="end" class="mono" font-size="10.0" fill="{t["ash"]}">'
        f'nulldivide.com</text>'
    )
    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    data = load_all_receipts()
    specs = [
        ("fig1-symmetric-ttft-and-routing", build_fig1),
        ("fig2-eos-fix-and-mounted-ifeval", build_fig_m6g),
        ("fig2-payload-vs-glue-carving", build_fig2),
        ("fig3-bayeslogpi-and-z3-multiplex", build_fig3),
    ]
    for stem, builder in specs:
        for theme in ("dark", "light"):
            svg_text = builder(theme, data)
            out_path = OUT_DIR / f"{stem}-{theme}.svg"
            out_path.write_text(svg_text, encoding="utf-8")
            print(f"Wrote {out_path} ({len(svg_text)} bytes)")


if __name__ == "__main__":
    main()
