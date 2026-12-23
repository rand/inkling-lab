#!/usr/bin/env python3
"""DOC-358 Phase A + B (v6): Bitwise Determinism Frontier (TBIK v6 w/ grouped RMSNorm) & Exact SpecDec on GB10 ($0).

Runs on `phlogiston` GB10 using cached `Qwen4-35B-A3B-FP8` + `Looped-Qwen4-35B-A3B` (`alesha-v3`).
Includes automatic fail-fast deep op-level diagnosis if any TBIK mode has non-zero Phase A drift.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os
_eng_dir = os.environ.get("LOOPED_QWEN4_ENGINE_DIR", ".")
if _eng_dir not in sys.path:
    sys.path.append(_eng_dir)

import tbik_triton as tbik


def verify_loopmax_selection_counterexample() -> dict[str, Any]:
    q = np.array([0.9, 0.1], dtype=np.float64)
    s = np.array([0.5, 0.5], dtype=np.float64)
    p = np.array([0.5, 0.5], dtype=np.float64)
    a1 = np.minimum(1.0, s / q)
    p_branch_acc_0 = q[0] * a1[0]
    p_branch_acc_1 = q[1] * a1[1]
    p_branch_corr_1 = q[0] * (1.0 - a1[0])
    a2_q = np.minimum(1.0, p / q)
    a2_s = np.minimum(1.0, p / s)
    naive_out = np.zeros(2, dtype=np.float64)
    naive_out[0] += p_branch_acc_0 * a2_q[0]
    naive_out[1] += p_branch_acc_0 * (1.0 - a2_q[0])
    naive_out[1] += p_branch_acc_1 * a2_q[1]
    naive_out[1] += p_branch_corr_1 * a2_s[1]
    stage1_law = q * a1 + (1.0 - np.sum(q * a1)) * np.maximum(0.0, s - q) / np.maximum(1e-15, np.sum(np.maximum(0.0, s - q)))
    exact_two_stage = stage1_law * a2_s + (1.0 - np.sum(stage1_law * a2_s)) * np.maximum(0.0, p - s) / max(1e-15, np.sum(np.maximum(0.0, p - s)))
    assert abs(naive_out[0] - 5.0 / 18.0) < 1e-12
    assert abs(exact_two_stage[0] - 0.5) < 1e-12 and abs(exact_two_stage[1] - 0.5) < 1e-12
    return {
        "naive_selection_conditioned": [round(float(naive_out[0]), 6), round(float(naive_out[1]), 6)],
        "exact_two_stage": [round(float(exact_two_stage[0]), 6), round(float(exact_two_stage[1]), 6)],
        "target_p": [0.5, 0.5],
        "passed": True,
    }


@torch.no_grad()
def verify_tbik_microkernels_cuda() -> dict[str, Any]:
    """Verify 0.00e+00 bit-exact M=1 vs M in {2, 3, 4, 8, 16, 32} for all 5 TBIK ops (incl. grouped RMSNorm)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(358)
    res: dict[str, Any] = {}
    ms = (2, 3, 4, 8, 16, 32)

    # 1. RMSNorm
    x = torch.randn(32, 2048, device=dev, dtype=torch.bfloat16)
    w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    y1 = torch.cat([tbik.tbik_rmsnorm(x[i : i + 1], w, 1e-6, add_one=True) for i in range(32)], dim=0)
    res["rmsnorm_max_diff"] = {str(m): float((tbik.tbik_rmsnorm(x[:m], w, 1e-6, add_one=True).float() - y1[:m].float()).abs().max().item()) for m in ms}

    # 2. Grouped RMSNorm (hc_norm: 4 x 2048 = 8192)
    xg = torch.randn(1, 32, 8192, device=dev, dtype=torch.bfloat16)
    wg = torch.randn(8192, device=dev, dtype=torch.bfloat16)
    yg1 = torch.cat([tbik.tbik_grouped_rmsnorm(xg[:, i : i + 1, :], wg, 1e-6, 2048, add_one=True) for i in range(32)], dim=1)
    res["grouped_rmsnorm_max_diff"] = {str(m): float((tbik.tbik_grouped_rmsnorm(xg[:, :m, :], wg, 1e-6, 2048, add_one=True).float() - yg1[:, :m, :].float()).abs().max().item()) for m in ms}

    # 3. BF16 Linear
    wl = torch.randn(512, 2048, device=dev, dtype=torch.bfloat16) * 0.02
    bl = torch.randn(512, device=dev, dtype=torch.bfloat16) * 0.01
    yl1 = torch.cat([tbik.tbik_bf16_linear(x[i : i + 1], wl, bl) for i in range(32)], dim=0)
    res["bf16_linear_max_diff"] = {str(m): float((tbik.tbik_bf16_linear(x[:m], wl, bl).float() - yl1[:m].float()).abs().max().item()) for m in ms}

    # 4. Blockwise FP8 Linear
    wf = (torch.randn(512, 2048, device=dev, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    sf = torch.rand(4, 16, device=dev, dtype=torch.float32) * 0.05 + 0.01
    yf1 = torch.cat([tbik.tbik_fp8_linear(x[i : i + 1], wf, sf) for i in range(32)], dim=0)
    res["fp8_linear_max_diff"] = {str(m): float((tbik.tbik_fp8_linear(x[:m], wf, sf).float() - yf1[:m].float()).abs().max().item()) for m in ms}

    # 5. FP8 Batched Experts (S = M * 8)
    we = (torch.randn(16, 256, 2048, device=dev, dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    se = torch.rand(16, 2, 16, device=dev, dtype=torch.float32) * 0.05 + 0.01
    eids = torch.randint(0, 16, (32 * 8,), device=dev, dtype=torch.long)
    xs = x.repeat_interleave(8, dim=0)
    ye1 = torch.cat([tbik.tbik_fp8_batched_expert_matmul(xs[i * 8 : (i + 1) * 8], we, se, expert_ids=eids[i * 8 : (i + 1) * 8]) for i in range(32)], dim=0)
    res["fp8_experts_max_diff"] = {
        str(m): float((tbik.tbik_fp8_batched_expert_matmul(xs[: m * 8], we, se, expert_ids=eids[: m * 8]).float() - ye1[: m * 8].float()).abs().max().item())
        for m in ms
    }

    worst = max(max(d.values()) for d in res.values())
    res["all_bit_exact_zero"] = worst == 0.0
    print(f"[Microkernel TBIK v6 Gate] worst_diff={worst:.2e} | details={res}", flush=True)
    assert worst == 0.0, f"TBIK v6 microkernel not bit-exact: {res}"
    return res


@torch.no_grad()
def diagnose_first_diff(engine, model, snap0, ar_toks, K: int, patch_experts: bool, dev) -> None:
    """Deep per-submodule & per-tuple-output first-diff trace when Phase A is non-zero."""
    from looped_qwen4_engine import LoopedT3Cache, restore_target_state

    records: list[tuple[str, torch.Tensor]] = []
    handles = []

    def make_hook(tag: str):
        def _hook(_mod, _inp, out):
            if isinstance(out, tuple):
                for ti, item in enumerate(out):
                    if isinstance(item, torch.Tensor):
                        records.append((f"{tag}[{ti}]", item.detach().float().cpu()))
            elif isinstance(out, torch.Tensor):
                records.append((tag, out.detach().float().cpu()))
        return _hook

    for lid, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(make_hook(f"L{lid:02d}")))
        if layer.ple is not None:
            handles.append(layer.ple.register_forward_hook(make_hook(f"L{lid:02d}.ple")))
        handles.append(layer.attn_hyper_connection.hc_norm.register_forward_hook(make_hook(f"L{lid:02d}.ahc.norm")))
        handles.append(layer.attn_hyper_connection.input_mix_weight_down.register_forward_hook(make_hook(f"L{lid:02d}.ahc.dn")))
        handles.append(layer.attn_hyper_connection.input_mix_weight_up.register_forward_hook(make_hook(f"L{lid:02d}.ahc.up")))
        handles.append(layer.attn_hyper_connection.register_forward_hook(make_hook(f"L{lid:02d}.ahc")))
        if layer.layer_type == "linear_attention":
            handles.append(layer.linear_attn.register_forward_hook(make_hook(f"L{lid:02d}.gdn")))
        else:
            handles.append(layer.self_attn.indexer.register_forward_hook(make_hook(f"L{lid:02d}.qsa_idx")))
            handles.append(layer.self_attn.register_forward_hook(make_hook(f"L{lid:02d}.qsa")))
        handles.append(layer.mlp_hyper_connection.hc_norm.register_forward_hook(make_hook(f"L{lid:02d}.mhc.norm")))
        handles.append(layer.mlp_hyper_connection.register_forward_hook(make_hook(f"L{lid:02d}.mhc")))
        handles.append(layer.mlp.gate.register_forward_hook(make_hook(f"L{lid:02d}.gate")))
        handles.append(layer.mlp.experts.register_forward_hook(make_hook(f"L{lid:02d}.exp")))
        handles.append(layer.mlp.shared_expert.register_forward_hook(make_hook(f"L{lid:02d}.sh_exp")))
        handles.append(layer.mlp.register_forward_hook(make_hook(f"L{lid:02d}.mlp")))

    try:
        with tbik.activate_tbik_qwen4(max_batch_m=32, patch_experts=patch_experts, patch_gdn=True):
            c_ar = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            restore_target_state(c_ar, snap0)
            ar_recs = []
            for j in range(K + 1):
                records.clear()
                engine.forward_t3(torch.tensor([[ar_toks[j]]], dtype=torch.long, device=dev), c_ar)
                ar_recs.append(list(records))

            c_blk = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            restore_target_state(c_blk, snap0)
            records.clear()
            engine.forward_t3(torch.tensor([ar_toks[: K + 1]], dtype=torch.long, device=dev), c_blk)
            blk_recs = list(records)

        print(f"\n[DEEP FIRST-DIFF DIAG | patch_experts={patch_experts} K={K}]", flush=True)
        shown = 0
        for idx, (tag, b_ten) in enumerate(blk_recs):
            diffs = []
            for j in range(K + 1):
                a_tag, a_ten = ar_recs[j][idx]
                assert a_tag == tag
                if b_ten.ndim >= 2 and b_ten.shape[1] == K + 1:
                    b_j = b_ten[:, j : j + 1, ...]
                elif b_ten.ndim >= 2 and b_ten.shape[0] == K + 1:
                    b_j = b_ten[j : j + 1, ...]
                else:
                    diffs.append(-1.0)
                    continue
                if a_ten.shape != b_j.shape:
                    diffs.append(-2.0)
                    continue
                diffs.append(float((b_j - a_ten).abs().max().item()))
            if max(diffs) > 0.0:
                print(f"  visit#{idx:04d} {tag:18s} | max={max(diffs):.6e} | per_tok={[round(x, 6) for x in diffs]}", flush=True)
                shown += 1
                if shown >= 20:
                    break
        if shown == 0:
            print("  ALL hooked tensors 0.00e+00 (check final norm / lm_head / adapter)!", flush=True)
    finally:
        for h in handles:
            h.remove()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen4-dir", type=str, default=os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub") + "/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e")
    ap.add_argument("--looped-ckpt", type=str, default=os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub") + "/models--sliderforthewin--Looped-Qwen4-35B-A3B/snapshots/1574631bdf25566d969a65292cc41234da4228c8/ckpt_best_alesha_v3.safetensors")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--num-prompts", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--require-bit-exact", action="store_true", help="Exit 2 with deep trace if neither TBIK mode hits 0.000000 across K=1..15.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    s0_loopmax = verify_loopmax_selection_counterexample()
    print(f"[Stage 0A PASS] LoopMax selection-conditioned counterexample={s0_loopmax['naive_selection_conditioned']} vs exact 2-stage={s0_loopmax['exact_two_stage']}", flush=True)
    s0_micro = verify_tbik_microkernels_cuda()

    from looped_qwen4_engine import (
        LoopedQwen4Engine,
        LoopedQwen4V22Adapter,
        LoopedT3Cache,
        Qwen4MTPHead,
        enable_deterministic_qsa_topk,
        restore_target_state,
        snapshot_target_state,
    )
    from run_h_m3q_qwen4 import (
        EXPECTED_LOOPED_V22_SHA256,
        HELD_OUT_PROMPTS,
        _install_exact_t1_gdn_fix,
        format_qwen4_chat,
        load_qwen4_fp8_backbone,
    )

    _install_exact_t1_gdn_fix()
    enable_deterministic_qsa_topk()
    model, tokenizer, _ = load_qwen4_fp8_backbone(args.qwen4_dir, experts_impl="batched_mm")
    dev = model.model.embed_tokens.weight.device
    adapter, _ = LoopedQwen4V22Adapter.from_checkpoint(args.looped_ckpt, expected_sha256=EXPECTED_LOOPED_V22_SHA256, device=dev)
    mtp_head, mtp_info = Qwen4MTPHead.from_qwen4_checkpoint(
        args.qwen4_dir, model.config, device=dev, dtype=torch.bfloat16, experts_impl="batched_mm"
    )
    print(f"[DOC-358 v6] Loaded MTP head: {mtp_info}", flush=True)
    engine = LoopedQwen4Engine(model, adapter, mtp_head=mtp_head)
    eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    if getattr(model.config, "eos_token_id", None) is not None:
        cfg_eos = model.config.eos_token_id
        if isinstance(cfg_eos, (list, tuple)):
            eos_ids.update(int(x) for x in cfg_eos)
        else:
            eos_ids.add(int(cfg_eos))

    # 2. Phase A: Full 72-visit Bitwise Determinism Frontier across K in {1, 2, 3, 5, 7, 15}
    probe_ids = tokenizer.encode(format_qwen4_chat("Compute 17 * 23 and explain each arithmetic step clearly.", thinking=False))
    phase_a: dict[str, Any] = {}
    saved_probe: dict[str, tuple[Any, list[int]]] = {}
    for mode_name, ctx_fn in [
        ("raw_cublas", contextlib.nullcontext),
        ("tbik_no_exp", lambda: tbik.activate_tbik_qwen4(max_batch_m=32, patch_experts=False, patch_gdn=True)),
        ("tbik_full", lambda: tbik.activate_tbik_qwen4(max_batch_m=32, patch_experts=True, patch_gdn=True)),
    ]:
        mode_res: dict[str, Any] = {}
        with torch.no_grad(), ctx_fn():
            c0 = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            p_lg = engine.forward_t3(torch.tensor([probe_ids], dtype=torch.long, device=dev), c0)
            tok0 = int(p_lg[0, -1].argmax().item())
            snap0 = snapshot_target_state(c0, token_history=probe_ids, pending_anchor=tok0, compress_ratio=engine.compress_ratio)
            c_ar = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            restore_target_state(c_ar, snap0)
            ar_toks = [tok0]
            ar_lgs = []
            for s in range(16):
                lg = engine.forward_t3(torch.tensor([[ar_toks[s]]], dtype=torch.long, device=dev), c_ar)[0, -1].float().cpu()
                ar_lgs.append(lg)
                ar_toks.append(int(lg.argmax().item()))
            saved_probe[mode_name] = (snap0, ar_toks)

            for K in (1, 2, 3, 5, 7, 15):
                c_blk = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
                restore_target_state(c_blk, snap0)
                t_s = time.perf_counter()
                blk_lg = engine.forward_t3(torch.tensor([ar_toks[: K + 1]], dtype=torch.long, device=dev), c_blk)[0].float().cpu()
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t_s) * 1e3
                max_diff = 0.0
                max_kl = 0.0
                am_ok = 0
                for j in range(K + 1):
                    d = float((blk_lg[j] - ar_lgs[j]).abs().max().item())
                    p = F.softmax(ar_lgs[j], dim=-1)
                    kl = float((p * (F.log_softmax(ar_lgs[j], dim=-1) - F.log_softmax(blk_lg[j], dim=-1))).sum().clamp(min=0.0).item())
                    max_diff = max(max_diff, d)
                    max_kl = max(max_kl, kl)
                    if int(blk_lg[j].argmax().item()) == int(ar_lgs[j].argmax().item()):
                        am_ok += 1
                mode_res[f"K{K}"] = {
                    "max_logit_diff": round(max_diff, 6),
                    "max_kl": round(max_kl, 6),
                    "argmax_match": f"{am_ok}/{K+1}",
                    "ms": round(ms, 2),
                }
        phase_a[mode_name] = mode_res
        print(f"[Phase A | {mode_name:11s}] " + " | ".join(f"{k}: diff={v['max_logit_diff']:.4f} kl={v['max_kl']:.5f} am={v['argmax_match']} ({v['ms']:.1f}ms)" for k, v in mode_res.items()), flush=True)

    no_exp_exact = all(v["max_logit_diff"] == 0.0 for v in phase_a["tbik_no_exp"].values())
    full_exact = all(v["max_logit_diff"] == 0.0 for v in phase_a["tbik_full"].values())
    if not (no_exp_exact or full_exact):
        # Run immediate deep diagnosis on first failing K for both modes
        for mname, pexp in [("tbik_no_exp", False), ("tbik_full", True)]:
            bad_ks = [int(k[1:]) for k, v in phase_a[mname].items() if v["max_logit_diff"] > 0.0]
            if bad_ks:
                snap0, ar_toks = saved_probe[mname]
                diagnose_first_diff(engine, model, snap0, ar_toks, min(bad_ks), pexp, dev)
        if args.require_bit_exact:
            print("[FAIL-FAST] Neither TBIK mode hit 0.000000 across K=1..15; exiting 2 after diagnosis.", flush=True)
            sys.exit(2)

    if no_exp_exact:
        best_patch_exp = False
        best_tbik_name = "tbik_no_exp"
    else:
        best_patch_exp = True
        best_tbik_name = "tbik_full"
    print(f"[Phase B] Selected fastest bit-exact TBIK mode: {best_tbik_name} (patch_experts={best_patch_exp}, no_exp_exact={no_exp_exact}, full_exact={full_exact})", flush=True)

    # 3. Phase B: End-to-end 12-prompt SpecDec Throughput + Exact Token Match Benchmark
    prompts = list(HELD_OUT_PROMPTS[: args.num_prompts])
    phase_b_rows = []
    for p_idx, item in enumerate(prompts):
        pid = item["id"]
        prompt_ids = tokenizer.encode(format_qwen4_chat(item["prompt"], thinking=bool(item["thinking"])))
        row: dict[str, Any] = {"id": pid, "domain": item["domain"], "thinking": bool(item["thinking"]), "prompt_len": len(prompt_ids)}

        with torch.no_grad(), tbik.activate_tbik_qwen4(max_batch_m=32, patch_experts=best_patch_exp, patch_gdn=True):
            res_t3 = engine.generate_ar_t3(prompt_ids, args.max_new_tokens, eos_token_ids=eos_ids)
            res_t1 = engine.generate_ar_t1(prompt_ids, args.max_new_tokens, eos_token_ids=eos_ids)
            res_mtp_tbik = engine.generate_specdec_mtp(prompt_ids, args.max_new_tokens, K=5, target_mode="t3", eos_token_ids=eos_ids)
            res_sh28_tbik = engine.generate_specdec_shared_prefix_28(prompt_ids, args.max_new_tokens, K=3, eos_token_ids=eos_ids)

        with torch.no_grad():
            res_t3_raw = engine.generate_ar_t3(prompt_ids, args.max_new_tokens, eos_token_ids=eos_ids)
            res_mtp_raw = engine.generate_specdec_mtp(prompt_ids, args.max_new_tokens, K=5, target_mode="t3", eos_token_ids=eos_ids)

        t3_toks = res_t3["tokens"]
        t3_raw_toks = res_t3_raw["tokens"]
        t3_tps = float(res_t3["tok_per_s"])
        t1_tps = float(res_t1["tok_per_s"])
        t3_raw_tps = float(res_t3_raw["tok_per_s"])

        for name, res, ref_tps, ref_toks in [
            ("mtp_k5_tbik", res_mtp_tbik, t3_tps, t3_toks),
            ("shared28_k3_tbik", res_sh28_tbik, t3_tps, t3_toks),
            ("mtp_k5_raw", res_mtp_raw, t3_raw_tps, t3_raw_toks),
        ]:
            sp_t3 = float(res["tok_per_s"]) / max(1e-9, ref_tps)
            sp_t1 = float(res["tok_per_s"]) / max(1e-9, t1_tps)
            exact = list(res["tokens"]) == list(ref_toks)
            row[name] = {
                "tok_per_s": round(float(res["tok_per_s"]), 3),
                "speedup_vs_t3": round(sp_t3, 4),
                "speedup_vs_t1": round(sp_t1, 4),
                "alpha": round(float(res.get("alpha_empirical", 0.0)), 4),
                "exact_token_match": exact,
            }
        row["t3_tbik_tps"] = round(t3_tps, 3)
        row["t1_tbik_tps"] = round(t1_tps, 3)
        row["t3_raw_tps"] = round(t3_raw_tps, 3)
        row["t3_tbik_vs_raw_overhead"] = round(t3_raw_tps / max(1e-9, t3_tps), 4)
        phase_b_rows.append(row)
        print(
            f"  [{p_idx+1:2d}/{len(prompts)} {pid:10s}] T3_tbik={t3_tps:5.2f} t/s (T1={t1_tps:5.2f}) | "
            f"MTP5_TBIK={row['mtp_k5_tbik']['speedup_vs_t3']:.3f}x vs T3 ({row['mtp_k5_tbik']['speedup_vs_t1']:.3f}x vs T1, exact={row['mtp_k5_tbik']['exact_token_match']}) | "
            f"SH28_TBIK={row['shared28_k3_tbik']['speedup_vs_t3']:.3f}x (exact={row['shared28_k3_tbik']['exact_token_match']}) | "
            f"MTP5_RAW={row['mtp_k5_raw']['speedup_vs_t3']:.3f}x (exact={row['mtp_k5_raw']['exact_token_match']})",
            flush=True,
        )

    def _geomean(vals: list[float]) -> float:
        return float(math.exp(sum(math.log(max(1e-9, v)) for v in vals) / max(1, len(vals))))

    summary = {}
    for arm in ("mtp_k5_tbik", "shared28_k3_tbik", "mtp_k5_raw"):
        s_t3 = [r[arm]["speedup_vs_t3"] for r in phase_b_rows]
        s_t1 = [r[arm]["speedup_vs_t1"] for r in phase_b_rows]
        ex = [r[arm]["exact_token_match"] for r in phase_b_rows]
        summary[arm] = {
            "geomean_vs_t3": round(_geomean(s_t3), 4),
            "median_vs_t3": round(float(np.median(s_t3)), 4),
            "geomean_vs_t1": round(_geomean(s_t1), 4),
            "median_vs_t1": round(float(np.median(s_t1)), 4),
            "exact_token_match_rate": round(sum(1 for x in ex if x) / max(1, len(ex)), 4),
            "exact_matches": f"{sum(1 for x in ex if x)}/{len(ex)}",
        }
    print("\n=== DOC-358 PHASE A+B v6 SUMMARY ===", flush=True)
    for arm, d in summary.items():
        print(f"  {arm:18s}: vs_T3={d['geomean_vs_t3']:.3f}x (med {d['median_vs_t3']:.3f}x) | vs_T1={d['geomean_vs_t1']:.3f}x | exact={d['exact_matches']} ({100*d['exact_token_match_rate']:.1f}%)", flush=True)

    receipt = {
        "experiment_id": "DOC-358-PhaseAB-TBIK-v6-Qwen4",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
        "stage0_loopmax_counterexample": s0_loopmax,
        "stage0_microkernel_tbik": s0_micro,
        "phase_a_determinism_frontier": phase_a,
        "best_tbik_mode": best_tbik_name,
        "phase_b_summary": summary,
        "phase_b_rows": phase_b_rows,
    }
    out_path = out_dir / "doc358_phase_ab_tbik_v6_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[DOC-358 PHASE A+B v6 COMPLETE in {time.time()-t0:.1f}s] -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
