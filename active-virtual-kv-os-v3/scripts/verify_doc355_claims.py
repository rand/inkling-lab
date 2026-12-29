#!/usr/bin/env python3
"""Mechanically verify every empirical claim, Shapley identity, causal delta,
and Rate-Distortion table entry for `active-virtual-kv-os-v3` (DOC-355) directly
against the bundled raw JSON receipts in `receipts/`.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent.parent
RECEIPT_DIR = Path(os.environ.get("DOC355_RECEIPT_DIR", str(BUNDLE_DIR / "receipts")))


def load_json(name: str) -> dict:
    p = RECEIPT_DIR / name
    assert p.is_file(), f"Missing required receipt: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def close(a: float, b: float, tol: float = 1e-4, msg: str = "") -> None:
    assert abs(a - b) <= tol, f"{msg}: got {a}, expected {b} (tol={tol})"


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Lab 1 (Exact 2^8 = 256 Shapley & Mobius Decomposition) & Lab 2
    # ------------------------------------------------------------------
    superlab = load_json("doc355_causal_kv_lab_receipt.json")
    l1 = superlab["lab1_256subset_decomp"]

    for key in ("nll_gain_all", "nll_gain_verbatim", "nll_gain_gist", "tf_exact_all", "tf_exact_verbatim", "tf_exact_gist"):
        block = l1[key]
        assert abs(block["shapley_sum_err"]) <= 1e-14, f"{key} shapley_sum_err={block['shapley_sum_err']}"
        s_sum = sum(block["shapley"].values())
        close(s_sum, block["gain_full"], 1e-4, f"{key} Shapley efficiency sum")

    # Gist dominance: L23_coda carries 75.7% of total NLL gain and +10.200 nats alone
    gist = l1["nll_gain_gist"]
    close(gist["gain_full"], 11.70028, 1e-4, "gist gain_full")
    close(gist["shapley"]["L23_coda"], 8.86216, 1e-4, "gist L23_coda shapley")
    gist_l23_share = gist["shapley"]["L23_coda"] / gist["gain_full"]
    close(gist_l23_share, 0.75743, 1e-4, "gist L23_coda share")
    gist_k1_gain = gist["pareto_frontier"][1]["val"] - gist["v_empty"]
    close(gist_k1_gain, 10.20013, 1e-4, "gist L23_coda solo gain")
    assert gist["top_pairwise_interactions"][0]["pair"] == "L23_coda+L17_r2"
    close(gist["top_pairwise_interactions"][0]["inter"], -2.25997, 1e-4, "gist L23+L17_r2 redundancy")

    # Verbatim gateway-relay + Pass-0 interference
    verb = l1["nll_gain_verbatim"]
    close(verb["gain_full"], 5.30635, 1e-4, "verb gain_full")
    assert verb["shapley"]["L11_r0"] < 0.0, "L11_r0 must have negative verbatim Shapley"
    close(verb["shapley"]["L11_r0"], -0.04893, 1e-4, "verb L11_r0 shapley")
    assert verb["top_pairwise_interactions"][0]["pair"] == "L5_pre+L23_coda"
    close(verb["top_pairwise_interactions"][0]["inter"], 1.11224, 1e-4, "verb L5+L23 synergy")

    # Dropping L17_r0 (k=7 mask=251 vs k=8 mask=255) jumps verbatim TF-exact 75.0% -> 91.7% & halves NLL
    v_tf = l1["tf_exact_verbatim"]
    close(v_tf["pareto_frontier"][7]["val"], 0.91667, 1e-4, "verb k=7 TF exact")
    close(v_tf["pareto_frontier"][8]["val"], 0.75, 1e-4, "verb k=8 TF exact")
    assert v_tf["pareto_frontier"][7]["mask"] == 251
    close(-verb["pareto_frontier"][7]["val"], 0.07029, 1e-4, "verb k=7 NLL")
    close(-verb["pareto_frontier"][8]["val"], 0.14211, 1e-4, "verb k=8 NLL")

    # Lab 2: M7 Neural Causal Interferometry
    l2 = superlab["lab2_m7_interferometry"]["masks"]
    l5_orth = l2["L5_only"]["orthogonal"]["kl_vs_loglin"]
    l5_cont = l2["L5_only"]["contradictory"]["kl_vs_loglin"]
    all_orth = l2["all_8slots"]["orthogonal"]["kl_vs_loglin"]
    all_cont = l2["all_8slots"]["contradictory"]["kl_vs_loglin"]
    close(l5_orth, 0.1509, 1e-4, "L5_only orth KL")
    close(l5_cont, 0.42189, 1e-4, "L5_only cont KL")
    close(all_orth, 6.40713, 1e-4, "all_8slots orth KL")
    close(all_cont, 10.86736, 1e-4, "all_8slots cont KL")
    close(all_orth / l5_orth, 42.459, 0.05, "42.5x orth additivity gap")
    close(all_cont / l5_cont, 25.759, 0.05, "25.8x cont additivity gap")
    close(l5_cont / l5_orth, 2.796, 0.01, "2.80x contradiction ratio at L5")

    # ------------------------------------------------------------------
    # 2. Lab 3 v2: Append-Only Positive-Softmax Override vs O(1) Swap
    # ------------------------------------------------------------------
    l3 = load_json("doc355_override_lab3_v2_receipt.json")
    assert l3["unpatched"]["tgt_old"] == 6 and l3["unpatched"]["tgt_n"] == 8
    assert l3["unpatched"]["prot_ok"] == 6 and l3["unpatched"]["prot_n"] == 16
    sweep = {row["delta_b"]: row for row in l3["override_sweep"]}
    assert sweep[0.0]["prot_ok"] == 6
    assert sweep[2.0]["prot_ok"] == 5
    for db in (4.0, 6.0, 8.0, 10.0):
        assert sweep[db]["prot_ok"] == 0, f"Expected prot_ok=0 at delta_b={db}"
    close(sweep[10.0]["prot_kl_mean"], 1.389961, 1e-4, "Lab 3 max prot KL")
    assert max(row["tgt_new"] for row in l3["override_sweep"]) == 2

    geom = {(r["pos"], r["slot"]): r for r in l3["query_geometry"]}
    assert geom[("M5b_entity_tok", "L5_pre")]["clear_17_034_head"] == 12
    assert geom[("M5b_entity_tok", "L5_pre")]["clear_17_034_gqa"] == 0
    assert geom[("M5b_gen_tok", "L5_pre")]["clear_17_034_head"] == 0
    assert geom[("M5b_gen_tok", "L5_pre")]["clear_17_034_gqa"] == 0

    # ------------------------------------------------------------------
    # 3. Full Compression Ladder & Matched Controls on Live 4-Bit Metal 4
    # ------------------------------------------------------------------
    uncomp = load_json("stage2_sealed_raw_endmsg_p25_d10_receipt.json")
    s0_full_q4 = load_json("step0_f1_full_all8_q4_receipt.json")
    s0_mp32 = load_json("step0_v6_step0_meanpool_m32_q4_receipt.json")
    s0_surp48 = load_json("step0_b1_surpspan48_all8_q4_receipt.json")
    v6_l = load_json("step0_v6_spanmerge_c3_m32_q4_learned_receipt.json")
    v6_p = load_json("step0_v6_spanmerge_c3_m32_q4_policy_receipt.json")
    v7_l = load_json("step0_v7_shapley248_q4_learned_receipt.json")
    v7_p = load_json("step0_v7_shapley248_q4_policy_receipt.json")
    v7_np0 = load_json("step0_v7_shapley248_q4_learned_nopass0_receipt.json")
    v7b_l = load_json("step0_v7b_pinned248_q4_learned_receipt.json")
    v8_l = load_json("step0_v8_infopartition248_q4_learned_receipt.json")
    v8_p = load_json("step0_v8_infopartition248_q4_policy_receipt.json")
    v8_np0 = load_json("step0_v8_infopartition248_q4_learned_noP0_receipt.json")
    v8b_l = load_json("step0_v8b_infopartition408_q4_learned_receipt.json")
    v8b_p = load_json("step0_v8b_infopartition408_q4_policy_receipt.json")

    def lb(d: dict, arm: str = "ZRK3_SparseLex_Fixed") -> dict:
        return d["suite1_livingbench"]["arms"][arm]

    def hm5b(d: dict) -> dict:
        return d["suite2_hm5b_warm_f1"]["arms"]["ZRK3_Fixed_WarmF1"]

    def d3(d: dict) -> dict:
        return d["suite3_d3_long_context"]

    def s4a(d: dict, arm: str = "ZRK3_Fixed") -> dict:
        return d["suite4_mounted_ifeval_and_contam"]["part_a_mounted_ifeval"]["arms"][arm]

    def s4b(d: dict, arm: str = "ZRK3_Fixed_ForcedMount") -> dict:
        return d["suite4_mounted_ifeval_and_contam"]["part_b_borderline_contam"]["arms"][arm]

    # Exact baseline & ladder scores
    assert lb(uncomp, "TextRAG_SparseLex")["mem_pass"] == 59
    close(lb(uncomp, "TextRAG_SparseLex")["e2e_all_ms"], 1236.6, 0.2, "TextRAG E2E")
    close(lb(uncomp, "TextRAG_SparseLex")["ttft_all_ms"], 340.56, 0.1, "TextRAG TTFT")
    close(lb(uncomp, "TextRAG_SparseLex")["mean_gen_toks_all"], 55.30, 0.05, "TextRAG gen toks")

    assert lb(uncomp)["mem_pass"] == 57
    close(lb(uncomp)["e2e_all_ms"], 1100.15, 0.2, "Uncomp ZRK3 E2E")
    close(lb(uncomp)["ttft_all_ms"], 218.16, 0.1, "Uncomp ZRK3 TTFT")
    close(lb(uncomp)["mean_gen_toks_all"], 56.91, 0.05, "Uncomp ZRK3 gen toks")
    assert hm5b(uncomp)["all_exact"] == 73
    assert d3(uncomp)["totals_128"]["fixed_mem"] == 128
    close(d3(uncomp)["by_pos"]["8192"]["BayesLogPi_Fixed"]["live_kl_mean"], 0.006477, 1e-5, "Uncomp 8K KL")
    assert s4a(uncomp)["both_pass"] == 25
    assert s4b(uncomp)["task_pass"] == 31 and s4b(uncomp)["contam_leak"] == 0
    close(s4b(uncomp)["first_tok_kl_mean"], 0.256882, 1e-4, "Uncomp 4B KL")

    # Zero-shot collapse & full Q4
    assert lb(s0_full_q4)["mem_pass"] == 58 and s4a(s0_full_q4)["both_pass"] == 27
    close(s0_full_q4["lb_byte_stats"]["comp_mib"], 103.087, 0.05, "Full Q4 MiB")
    assert lb(s0_mp32)["mem_pass"] == 3 and hm5b(s0_mp32)["all_exact"] == 0 and s4a(s0_mp32)["both_pass"] == 0
    assert lb(s0_surp48)["mem_pass"] == 6 and hm5b(s0_surp48)["all_exact"] == 44 and s4a(s0_surp48)["both_pass"] == 0

    # v6, v7, v7b, v8, v8b
    ladder_checks = [
        ("v6", v6_l, 18.562, 10.03, 12.04, 29, 88, 105, 11, 30, 0),
        ("v7", v7_l, 17.982, 10.35, 12.43, 36, 93, 105, 11, 30, 0),
        ("v7b", v7b_l, 17.982, 10.35, 12.43, 42, 94, 126, 21, 31, 0),
        ("v8", v8_l, 17.982, 10.35, 12.43, 45, 93, 125, 19, 31, 0),
        ("v8b", v8b_l, 29.584, 6.29, 7.55, 52, 94, 128, 25, 30, 0),
    ]
    for name, rec, mib, r_unp, r_pg, lb_m, hm_m, d3_m, s4a_m, s4b_t, s4b_c in ladder_checks:
        close(rec["lb_byte_stats"]["comp_mib"], mib, 0.02, f"{name} MiB")
        close(rec["lb_byte_stats"]["ratio_vs_unpadded"], r_unp, 0.02, f"{name} unpad ratio")
        close(rec["lb_byte_stats"]["ratio_vs_paged"], r_pg, 0.02, f"{name} paged ratio")
        assert lb(rec)["mem_pass"] == lb_m, f"{name} LB {lb(rec)['mem_pass']} != {lb_m}"
        assert lb(rec)["unrel_pass"] == 20, f"{name} unrel != 20"
        assert hm5b(rec)["all_exact"] == hm_m, f"{name} H-M5b != {hm_m}"
        assert hm5b(rec)["hit_cap"] == 0, f"{name} H-M5b caps != 0"
        assert d3(rec)["totals_128"]["fixed_mem"] == d3_m, f"{name} D3 MEM != {d3_m}"
        assert d3(rec)["totals_128"]["fixed_live"] == 128, f"{name} D3 LIVE != 128"
        assert s4a(rec)["both_pass"] == s4a_m, f"{name} 4A != {s4a_m}"
        assert s4b(rec)["task_pass"] == s4b_t, f"{name} 4B task != {s4b_t}"
        assert s4b(rec)["contam_leak"] == s4b_c, f"{name} 4B contam != {s4b_c}"
        assert s4b(rec)["fmt_pass"] == 8, f"{name} 4B fmt != 8"

    # v8b specific highlights (including H-M5b chunk-length ratio and active slot vector count)
    assert lb(v8b_l)["echo_mem"] == 0 and lb(v8b_l)["hit_cap"] == 0
    close(lb(v8b_l)["ttft_all_ms"], 149.27, 0.1, "v8b TTFT")
    close(lb(v8b_l)["e2e_all_ms"], 726.59, 0.2, "v8b E2E")
    close(lb(v8b_l)["mean_gen_toks_all"], 53.09, 0.05, "v8b gen toks")
    close(v8b_l["lb_byte_stats"]["mean_kept_toks"], 51.0, 0.05, "v8b LB mean kept toks")
    close(v8b_l["hm5b_byte_stats"]["comp_mib"], 69.82, 0.05, "v8b H-M5b MiB")
    close(v8b_l["hm5b_byte_stats"]["ratio_vs_unpadded"], 2.66, 0.02, "v8b H-M5b unpad ratio")
    close(v8b_l["hm5b_byte_stats"]["ratio_vs_paged"], 3.93, 0.02, "v8b H-M5b paged ratio")
    assert hm5b(v8b_l)["verb_exact"] == 48 and hm5b(v8b_l)["gist_exact"] == 46
    v8b_8k_kl = d3(v8b_l)["by_pos"]["8192"]["BayesLogPi_Fixed"]["live_kl_mean"]
    close(v8b_8k_kl, 0.000632, 1e-5, "v8b 8K KL")
    close(d3(uncomp)["by_pos"]["8192"]["BayesLogPi_Fixed"]["live_kl_mean"] / v8b_8k_kl, 10.25, 0.1, "v8b 10.2x lower 8K KL")
    assert s4a(v8b_l)["by_family"]["all_caps_short"]["both"] == 3
    close(s4b(v8b_l)["first_tok_kl_mean"], 0.148169, 1e-4, "v8b 4B KL")

    # Matched causal controls (learned vs policy, and Pass-0 muted)
    assert lb(v6_l)["mem_pass"] - lb(v6_p)["mem_pass"] == 12   # 29 - 17
    assert lb(v7_l)["mem_pass"] - lb(v7_p)["mem_pass"] == 18   # 36 - 18
    assert lb(v8_l)["mem_pass"] - lb(v8_p)["mem_pass"] == 15   # 45 - 30
    assert lb(v8b_l)["mem_pass"] - lb(v8b_p)["mem_pass"] == 4  # 52 - 48
    assert s4a(v8b_l)["both_pass"] - s4a(v8b_p)["both_pass"] == 7  # 25 - 18
    assert lb(v7_l)["mem_pass"] - lb(v7_np0)["mem_pass"] == 4  # 36 - 32
    assert lb(v8_l)["mem_pass"] - lb(v8_np0)["mem_pass"] == 13 # 45 - 32

    # Training receipts sanity (note: v7 recorded m_closure=8 -> cfg.total_slot_vectors=312
    # while bug-dropping closure anchors to 248 live exported vectors; v7b/v8/v8b enforce fail-loud m_closure=2)
    v7_tr = load_json("spanmerge_v7_shapley248_receipt.json")
    assert sum(v7_tr["cfg"]["m_body_per_slot"]) == 248 and v7_tr["cfg"]["m_closure"] == 8
    for fn, exp_slots, exp_ratio in [
        ("spanmerge_v7b_pinned248_receipt.json", 248, 10.35),
        ("spanmerge_v8_infopartition248_receipt.json", 248, 10.35),
        ("spanmerge_v8b_infopartition408_receipt.json", 408, 6.29),
    ]:
        tr = load_json(fn)
        assert tr["cfg"]["total_slot_vectors"] == exp_slots, f"{fn} slot count mismatch"
        close(tr["projected_lb_unpadded_q4_ratio"], exp_ratio, 0.02, f"{fn} ratio")

    # Private path scan across entire bundle (avoid literal self-match)
    needles = ("/" + "Users/", "/" + "home/")
    bad_hits = []
    for p in BUNDLE_DIR.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".rs", ".json", ".md", ".txt", ".svg"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for needle in needles:
                if needle in txt:
                    bad_hits.append(f"{p.relative_to(BUNDLE_DIR)} contains {needle}")
    assert not bad_hits, f"Private paths found: {bad_hits}"

    print(
        json.dumps(
            {
                "all_verified": True,
                "zero_private_paths": True,
                "lab1_gist_l23_share_pct": round(100.0 * gist_l23_share, 2),
                "lab2_l5_additivity_ratio": round(all_orth / l5_orth, 2),
                "v8b_lb": f"{lb(v8b_l)['mem_pass']}/60 (policy {lb(v8b_p)['mem_pass']}/60)",
                "v8b_hm5b": f"{hm5b(v8b_l)['all_exact']}/96 (V={hm5b(v8b_l)['verb_exact']}/48)",
                "v8b_d3": f"{d3(v8b_l)['totals_128']['fixed_mem']}/128 (8K KL={v8b_8k_kl:.6f})",
                "v8b_4a": f"{s4a(v8b_l)['both_pass']}/32 (policy {s4a(v8b_p)['both_pass']}/32)",
                "v8b_4b": f"{s4b(v8b_l)['task_pass']}/32 (contam {s4b(v8b_l)['contam_leak']}/32, KL={s4b(v8b_l)['first_tok_kl_mean']:.4f})",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
