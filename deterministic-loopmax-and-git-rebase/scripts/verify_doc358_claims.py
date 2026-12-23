#!/usr/bin/env python3
"""Deterministic verification of all mathematical proofs, empirical receipts, and table claims
for `deterministic-loopmax-and-git-rebase` (DOC-358).

Zero external dependencies beyond Python 3 stdlib. Exits non-zero on any mismatch.
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent.parent
RECEIPTS = BUNDLE_DIR / "receipts"


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def verify_stage0a_loopmax_proof() -> dict:
    """Exact algebraic proof of LoopMax selection-conditioned bias vs exact two-stage composition."""
    # Example: q = (0.9, 0.1), s = (0.5, 0.5), p = (0.5, 0.5)
    q = (0.9, 0.1)
    s = (0.5, 0.5)
    p = (0.5, 0.5)
    a1 = [min(1.0, s[i] / q[i]) for i in range(2)]  # [5/9, 1]
    # Stage-1 conditional paths:
    # - accept x=0 from q: prob 0.9 * (5/9) = 0.5
    # - accept x=1 from q: prob 0.1 * 1     = 0.1
    # - reject x=0 -> residual draws x=1: prob 0.9 * (4/9) = 0.4
    p_acc_0 = q[0] * a1[0]
    p_acc_1 = q[1] * a1[1]
    p_corr_1 = q[0] * (1.0 - a1[0])
    assert abs((p_acc_0 + p_acc_1 + p_corr_1) - 1.0) < 1e-15

    # Naive Stage 2: uses min(1, p/q) on accepted tokens and min(1, p/s) on corrected tokens
    a2_q = [min(1.0, p[i] / q[i]) for i in range(2)]  # [5/9, 1]
    a2_s = [min(1.0, p[i] / s[i]) for i in range(2)]  # [1, 1]
    # Residual (p - q)+ is concentrated on x=1 (100%); (p - s)+ = 0
    naive_0 = p_acc_0 * a2_q[0]  # 0.5 * 5/9 = 5/18
    naive_1 = p_acc_0 * (1.0 - a2_q[0]) + p_acc_1 * a2_q[1] + p_corr_1 * a2_s[1]  # 13/18
    assert abs(naive_0 - 5.0 / 18.0) < 1e-15
    assert abs(naive_1 - 13.0 / 18.0) < 1e-15

    # Exact two-stage composition: Stage 1 emits X ~ s unconditionally -> Stage 2 ALWAYS verifies against s
    stage1_law = [p_acc_0, p_acc_1 + p_corr_1]
    assert abs(stage1_law[0] - s[0]) < 1e-15 and abs(stage1_law[1] - s[1]) < 1e-15
    exact_0 = stage1_law[0] * a2_s[0]
    exact_1 = stage1_law[1] * a2_s[1]
    assert abs(exact_0 - 0.5) < 1e-15 and abs(exact_1 - 0.5) < 1e-15

    return {
        "naive_selection_conditioned": [round(naive_0, 6), round(naive_1, 6)],
        "exact_two_stage": [round(exact_0, 6), round(exact_1, 6)],
        "tv_distortion": round(abs(naive_0 - 0.5), 6),
    }


def verify_maximal_coupling_theorem() -> dict:
    """Exact verification that maximal coupling matches target p marginally and achieves P(X'=X) = 1 - TV(p, q)."""
    q = [0.60, 0.25, 0.10, 0.05]
    p = [0.45, 0.35, 0.15, 0.05]
    tv = 0.5 * sum(abs(pi - qi) for pi, qi in zip(p, q))
    overlap = sum(min(pi, qi) for pi, qi in zip(p, q))
    assert abs(overlap - (1.0 - tv)) < 1e-15

    # Exact analytical output marginal of maximal coupling:
    # P(Y = i) = q_i * min(1, p_i / q_i) + (1 - sum_j min(p_j, q_j)) * max(0, p_i - q_i) / TV
    out_law = []
    for pi, qi in zip(p, q):
        acc = qi * min(1.0, pi / qi)
        rej_corr = tv * (max(0.0, pi - qi) / tv)
        out_law.append(acc + rej_corr)
    for pi, yi in zip(p, out_law):
        assert abs(pi - yi) < 1e-15

    # Monte Carlo confirmation (n=100,000)
    rng = random.Random(358)
    n_mc = 100_000
    accepted = 0
    counts = [0] * len(p)
    resid = [max(0.0, pi - qi) / tv for pi, qi in zip(p, q)]
    for _ in range(n_mc):
        # draw x ~ q
        u = rng.random()
        c = 0.0
        x = 0
        for idx, qi in enumerate(q):
            c += qi
            if u <= c:
                x = idx
                break
        if rng.random() < min(1.0, p[x] / q[x]):
            accepted += 1
            y = x
        else:
            u2 = rng.random()
            c2 = 0.0
            y = 0
            for idx, ri in enumerate(resid):
                c2 += ri
                if u2 <= c2:
                    y = idx
                    break
        counts[y] += 1
    emp_acc = accepted / n_mc
    max_marg_err = max(abs(counts[i] / n_mc - p[i]) for i in range(len(p)))
    assert abs(emp_acc - overlap) < 0.006, f"MC accept {emp_acc} vs exact {overlap}"
    assert max_marg_err < 0.006, f"MC marginal err {max_marg_err}"
    return {"exact_tv": round(tv, 6), "exact_accept": round(overlap, 6), "mc_accept": round(emp_acc, 6), "mc_max_marg_err": round(max_marg_err, 6)}


def verify_phase_ab_receipts() -> dict:
    v6 = json.loads((RECEIPTS / "doc358_phase_ab_tbik_v6_receipt.json").read_text())
    v5 = json.loads((RECEIPTS / "doc358_phase_ab_tbik_v5_receipt.json").read_text())
    hm3q_rows = [
        json.loads(line)
        for line in (RECEIPTS / "per_prompt_timings.jsonl").read_text().splitlines()
        if line.strip()
    ]
    hm3q_by_id = {r["prompt_id"]: r for r in hm3q_rows}

    # Stage 0 checks
    assert v6["stage0_loopmax_counterexample"]["passed"] is True
    assert v6["stage0_loopmax_counterexample"]["naive_selection_conditioned"] == [0.277778, 0.722222]
    assert v6["stage0_microkernel_tbik"]["all_bit_exact_zero"] is True
    for op in ("rmsnorm_max_diff", "grouped_rmsnorm_max_diff", "bf16_linear_max_diff", "fp8_linear_max_diff", "fp8_experts_max_diff"):
        assert all(v == 0.0 for v in v6["stage0_microkernel_tbik"][op].values()), f"Nonzero microkernel {op}"

    # Phase A: all K in {1,2,3,5,7,15} exact 0.000000 for both tbik_no_exp and tbik_full
    pa = v6["phase_a_determinism_frontier"]
    for mode in ("tbik_no_exp", "tbik_full"):
        for K in ("K1", "K2", "K3", "K5", "K7", "K15"):
            cell = pa[mode][K]
            assert cell["max_logit_diff"] == 0.0, f"{mode} {K} diff={cell['max_logit_diff']}"
            assert cell["max_kl"] == 0.0, f"{mode} {K} kl={cell['max_kl']}"
            num, den = map(int, cell["argmax_match"].split("/"))
            assert num == den

    # Phase A v5 pre-hc_norm failure check
    assert v5["phase_a_determinism_frontier"]["tbik_no_exp"]["K1"]["max_logit_diff"] == 0.570312
    assert v5["phase_b_summary"]["mtp_k5_tbik"]["exact_matches"] == "0/12"

    # Phase B exact aggregation check across all 12 prompts
    rows = v6["phase_b_rows"]
    assert len(rows) == 12
    t3_tbik = [r["t3_tbik_tps"] for r in rows]
    t3_raw = [r["t3_raw_tps"] for r in rows]
    t1_tbik = [r["t1_tbik_tps"] for r in rows]
    t1_raw = [hm3q_by_id[r["id"]]["stock_t1"]["tok_per_s"] for r in rows]
    mtp_tbik = [r["mtp_k5_tbik"]["tok_per_s"] for r in rows]
    sh28_tbik = [r["shared28_k3_tbik"]["tok_per_s"] for r in rows]
    mtp_raw = [r["mtp_k5_raw"]["tok_per_s"] for r in rows]

    sp_mtp_vs_t3_tbik = [r["mtp_k5_tbik"]["speedup_vs_t3"] for r in rows]
    sp_mtp_vs_t3_raw = [r["mtp_k5_tbik"]["tok_per_s"] / r["t3_raw_tps"] for r in rows]
    sp_mtp_vs_t1_tbik = [r["mtp_k5_tbik"]["speedup_vs_t1"] for r in rows]
    sp_mtp_vs_t1_raw = [r["mtp_k5_tbik"]["tok_per_s"] / hm3q_by_id[r["id"]]["stock_t1"]["tok_per_s"] for r in rows]
    sp_sh28_vs_t3_tbik = [r["shared28_k3_tbik"]["speedup_vs_t3"] for r in rows]
    sp_sh28_vs_t3_raw = [r["shared28_k3_tbik"]["tok_per_s"] / r["t3_raw_tps"] for r in rows]
    sp_raw_vs_t3_raw = [r["mtp_k5_raw"]["speedup_vs_t3"] for r in rows]

    assert abs(geomean(sp_mtp_vs_t3_tbik) - v6["phase_b_summary"]["mtp_k5_tbik"]["geomean_vs_t3"]) < 1e-3
    assert abs(geomean(sp_mtp_vs_t1_tbik) - v6["phase_b_summary"]["mtp_k5_tbik"]["geomean_vs_t1"]) < 1e-3
    assert abs(geomean(sp_sh28_vs_t3_tbik) - v6["phase_b_summary"]["shared28_k3_tbik"]["geomean_vs_t3"]) < 1e-3
    assert abs(geomean(sp_raw_vs_t3_raw) - v6["phase_b_summary"]["mtp_k5_raw"]["geomean_vs_t3"]) < 1e-3
    assert sum(1 for r in rows if r["mtp_k5_tbik"]["exact_token_match"]) == 12
    assert sum(1 for r in rows if r["shared28_k3_tbik"]["exact_token_match"]) == 12
    assert sum(1 for r in rows if r["mtp_k5_raw"]["exact_token_match"]) == 2

    return {
        "t3_tbik_gm": round(geomean(t3_tbik), 3),
        "t3_raw_gm": round(geomean(t3_raw), 3),
        "t1_tbik_gm": round(geomean(t1_tbik), 3),
        "t1_raw_hm3q_gm": round(geomean(t1_raw), 3),
        "mtp_k5_tbik_gm": round(geomean(mtp_tbik), 3),
        "shared28_k3_tbik_gm": round(geomean(sh28_tbik), 3),
        "mtp_k5_raw_gm": round(geomean(mtp_raw), 3),
        "mtp_tbik_vs_t3_tbik_gm": round(geomean(sp_mtp_vs_t3_tbik), 4),
        "mtp_tbik_vs_t3_raw_gm": round(geomean(sp_mtp_vs_t3_raw), 4),
        "mtp_tbik_vs_t1_tbik_gm": round(geomean(sp_mtp_vs_t1_tbik), 4),
        "mtp_tbik_vs_t1_raw_gm": round(geomean(sp_mtp_vs_t1_raw), 4),
        "sh28_tbik_vs_t3_tbik_gm": round(geomean(sp_sh28_vs_t3_tbik), 4),
        "sh28_tbik_vs_t3_raw_gm": round(geomean(sp_sh28_vs_t3_raw), 4),
        "mtp_tbik_vs_raw_tax_pct": round(100.0 * (1.0 - geomean(mtp_tbik) / geomean(mtp_raw)), 2),
    }


def verify_phase_c_receipts() -> dict:
    v1 = json.loads((RECEIPTS / "doc358_phase_c_git_rebase_receipt.json").read_text())
    v2_b32 = json.loads((RECEIPTS / "doc358_phase_c_v2_long_horizon_receipt.json").read_text())
    v2_b8 = json.loads((RECEIPTS / "doc358_phase_c_v2_long_horizon_b8_receipt.json").read_text())
    v3_g = json.loads((RECEIPTS / "doc358_phase_c_v3_unified_bi_receipt.json").read_text())
    v3_s = json.loads((RECEIPTS / "doc358_phase_c_v3_stochastic_receipt.json").read_text())

    # Stage 0A coupling check from Phase C v1
    c0 = v1["stage0a_coupling"]
    assert abs(c0["emp_reuse"] - c0["theory_reuse"]) < 0.001

    # Stage 0 Unified BI Gate: 0.000000 max_logit_diff & max_kl, 8/8 argmax
    assert v3_g["stage0_unified_bi"] == {"argmax_ok": 8, "max_kl": 0.0, "max_logit_diff": 0.0}
    assert v3_s["stage0_unified_bi"] == {"argmax_ok": 8, "max_kl": 0.0, "max_logit_diff": 0.0}

    # Greedy v3: 48/48 exact match across all 5 regimes, 0 stale, 3.196x E0a
    g_rows = v3_g["results"]["greedy_T0_unified_bi"]
    tot_n = sum(r["n"] for r in g_rows)
    tot_ex1 = sum(r["exact_match_reb1"] for r in g_rows)
    tot_ex2 = sum(r["exact_match_reb2"] for r in g_rows)
    tot_stale1 = sum(r["stale_v1_reb1"] for r in g_rows)
    tot_stale2 = sum(r["stale_v1_reb2"] for r in g_rows)
    assert tot_n == 48 and tot_ex1 == 48 and tot_ex2 == 48
    assert tot_stale1 == 0 and tot_stale2 == 0
    assert abs(g_rows[0]["speedup_reb1"] - 3.196) < 1e-3 and g_rows[0]["reuse_reb1_pct"] == 100.0

    # Mixed-precision v2 regressions on E0a
    e0a_b32 = v2_b32["results"]["greedy_T0"][0]
    e0a_b8 = v2_b8["results"]["greedy_T0"][0]
    assert e0a_b32["reuse_reb1_pct"] == 45.22 and e0a_b32["exact_match_reb1"] == 1
    assert e0a_b8["reuse_reb1_pct"] == 34.11 and e0a_b8["exact_match_reb1"] == 1

    # Stochastic v3: geometric reuse law E[min(Geom(tv)-1, L)] / L
    s_rows = v3_s["results"]["stochastic_T0.6_unified_bi"]
    assert abs(s_rows[0]["speedup_reb1"] - 3.319) < 1e-3 and s_rows[0]["reuse_reb1_pct"] == 100.0
    fit_errs = []
    for r in s_rows[1:]:
        tv = r["mean_prefix_tv"]
        L = r["avg_toks"]
        pred_pct = 100.0 * (((1.0 - tv) / tv) * (1.0 - (1.0 - tv) ** L)) / L
        fit_errs.append((r["regime"], round(r["reuse_reb1_pct"], 2), round(pred_pct, 2), round(r["reuse_reb1_pct"] - pred_pct, 2)))
    mae_pp = statistics.mean(abs(x[3]) for x in fit_errs)
    assert mae_pp < 1.5, f"Coupling law MAE too large: {mae_pp} pp"

    return {
        "greedy_v3_exact": f"{tot_ex1}/{tot_n}",
        "greedy_v3_e0a_speedup": g_rows[0]["speedup_reb1"],
        "stoch_v3_e0a_speedup": s_rows[0]["speedup_reb1"],
        "stoch_coupling_fit_pp": fit_errs,
        "stoch_coupling_mae_pp": round(mae_pp, 2),
    }


def verify_zero_private_paths() -> None:
    pat = re.compile(r"/(?:Users|home)/[a-zA-Z0-9_.-]+/")
    for p in BUNDLE_DIR.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts and p.name != "SHA256SUMS.txt":
            m = pat.findall(p.read_text(errors="ignore"))
            assert not m, f"Private path leaked in {p.relative_to(BUNDLE_DIR)}: {m}"


def main() -> None:
    s0_lm = verify_stage0a_loopmax_proof()
    s0_mc = verify_maximal_coupling_theorem()
    p_ab = verify_phase_ab_receipts()
    p_c = verify_phase_c_receipts()
    verify_zero_private_paths()
    report = {
        "stage0a_loopmax": s0_lm,
        "stage0a_maximal_coupling": s0_mc,
        "phase_ab_summary": p_ab,
        "phase_c_summary": p_c,
        "zero_private_paths": True,
        "all_verified": True,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
