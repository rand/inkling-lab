#!/usr/bin/env python3
"""Surgical layer-by-layer and submodule-by-submodule M=1 vs M=K+1 parity forensic for DOC-358 TBIK."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, ".")
sys.path.insert(0, os.environ.get("LOOPED_QWEN4_ENGINE_DIR", "."))

import tbik_triton as tbik
from looped_qwen4_engine import (
    LoopedQwen4Engine,
    LoopedQwen4V22Adapter,
    LoopedT3Cache,
    enable_deterministic_qsa_topk,
    restore_target_state,
    snapshot_target_state,
)
from run_h_m3q_qwen4 import (
    DEFAULT_LOOPED_V22_CKPT,
    DEFAULT_QWEN4_DIR,
    EXPECTED_LOOPED_V22_SHA256,
    _install_exact_t1_gdn_fix,
    format_qwen4_chat,
    load_qwen4_fp8_backbone,
)


def main() -> None:
    t0 = time.time()
    _install_exact_t1_gdn_fix()
    enable_deterministic_qsa_topk()
    model, tokenizer, _ = load_qwen4_fp8_backbone(DEFAULT_QWEN4_DIR, experts_impl="batched_mm")
    dev = model.model.embed_tokens.weight.device
    adapter, _ = LoopedQwen4V22Adapter.from_checkpoint(
        DEFAULT_LOOPED_V22_CKPT, expected_sha256=EXPECTED_LOOPED_V22_SHA256, device=dev
    )
    engine = LoopedQwen4Engine(model, adapter, mtp_head=None)

    # Check how @use_kernelized_func works on layer 0 (GDN) and layer 1 (PLE)
    import transformers.models.qwen4_moe.modeling_qwen4_moe as qm
    print("Layer 0 type:", model.model.layers[0].layer_type, "linear_attn cls:", type(model.model.layers[0].linear_attn))
    print("Layer 1 ple cls:", type(model.model.layers[1].ple))
    print("Layer 3 type:", model.model.layers[3].layer_type, "self_attn cls:", type(model.model.layers[3].self_attn))
    print("qm.causal_conv1d_fn:", type(qm.causal_conv1d_fn), getattr(qm.causal_conv1d_fn, "__dict__", {}))
    print("qm.torch_chunk_gated_delta_rule:", type(qm.torch_chunk_gated_delta_rule))

    probe_ids = tokenizer.encode(
        format_qwen4_chat("Compute 17 * 23 and explain each arithmetic step clearly.", thinking=False)
    )
    print(f"Probe len={len(probe_ids)} (len%4={len(probe_ids)%4})", flush=True)

    for mode_name, patch_exp in [("tbik_no_exp", False), ("tbik_full", True)]:
        print(f"\n================ MODE: {mode_name} ================", flush=True)
        with torch.no_grad(), tbik.activate_tbik_qwen4(max_batch_m=32, patch_experts=patch_exp, patch_gdn=True):
            c0 = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            p_lg = engine.forward_t3(torch.tensor([probe_ids], dtype=torch.long, device=dev), c0)
            tok0 = int(p_lg[0, -1].argmax().item())
            snap0 = snapshot_target_state(
                c0, token_history=probe_ids, pending_anchor=tok0, compress_ratio=engine.compress_ratio
            )

            # Hook every decoder layer and submodule
            records: list[tuple[str, torch.Tensor]] = []
            handles = []

            def make_hook(tag: str):
                def _hook(_mod, _inp, out):
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor):
                        records.append((tag, t.detach().float().cpu()))
                return _hook

            for lid, layer in enumerate(model.model.layers):
                handles.append(layer.register_forward_hook(make_hook(f"L{lid:02d}")))
                if layer.ple is not None:
                    handles.append(layer.ple.register_forward_hook(make_hook(f"L{lid:02d}.ple")))
                handles.append(layer.attn_hyper_connection.register_forward_hook(make_hook(f"L{lid:02d}.ahc")))
                if layer.layer_type == "linear_attention":
                    handles.append(layer.linear_attn.register_forward_hook(make_hook(f"L{lid:02d}.gdn")))
                else:
                    handles.append(layer.self_attn.indexer.register_forward_hook(make_hook(f"L{lid:02d}.qsa_idx")))
                    handles.append(layer.self_attn.register_forward_hook(make_hook(f"L{lid:02d}.qsa")))
                handles.append(layer.mlp_hyper_connection.register_forward_hook(make_hook(f"L{lid:02d}.mhc")))
                handles.append(layer.mlp.gate.register_forward_hook(make_hook(f"L{lid:02d}.gate")))
                handles.append(layer.mlp.experts.register_forward_hook(make_hook(f"L{lid:02d}.exp")))
                handles.append(layer.mlp.shared_expert.register_forward_hook(make_hook(f"L{lid:02d}.sh_exp")))
                handles.append(layer.mlp.register_forward_hook(make_hook(f"L{lid:02d}.mlp")))

            # Run 8 serial M=1 steps
            c_ar = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
            restore_target_state(c_ar, snap0)
            ar_toks = [tok0]
            ar_recs: list[list[tuple[str, torch.Tensor]]] = []
            ar_lgs = []
            for s in range(8):
                records.clear()
                lg = engine.forward_t3(torch.tensor([[ar_toks[s]]], dtype=torch.long, device=dev), c_ar)[0, -1].float().cpu()
                ar_recs.append(list(records))
                ar_lgs.append(lg)
                ar_toks.append(int(lg.argmax().item()))

            for K in (1, 2, 3, 7):
                c_blk = LoopedT3Cache.create(engine.config, engine.core_start, engine.core_end)
                restore_target_state(c_blk, snap0)
                records.clear()
                blk_lg = engine.forward_t3(torch.tensor([ar_toks[: K + 1]], dtype=torch.long, device=dev), c_blk)[0].float().cpu()
                blk_recs = list(records)
                max_lg_diff = max(float((blk_lg[j] - ar_lgs[j]).abs().max().item()) for j in range(K + 1))
                print(f"\n  --- {mode_name} K={K} (M={K+1}) | final max_logit_diff={max_lg_diff:.6f} | visits={len(blk_recs)} ---", flush=True)
                shown = 0
                for idx, (tag, b_ten) in enumerate(blk_recs):
                    # Compare each token j in 0..K
                    diffs_j = []
                    for j in range(K + 1):
                        a_tag, a_ten = ar_recs[j][idx]
                        assert a_tag == tag, f"Tag mismatch {a_tag} vs {tag}"
                        if b_ten.ndim == 3 and b_ten.shape[1] == K + 1:
                            b_j = b_ten[:, j : j + 1, :]
                        elif b_ten.ndim == 2 and b_ten.shape[0] == K + 1:
                            b_j = b_ten[j : j + 1, :]
                        else:
                            # e.g. qsa_idx [B, M, topk] or other
                            if b_ten.ndim >= 2 and b_ten.shape[1] == K + 1:
                                b_j = b_ten[:, j : j + 1, ...]
                            else:
                                diffs_j.append(-1.0)
                                continue
                        if a_ten.shape != b_j.shape:
                            diffs_j.append(-2.0)
                            continue
                        diffs_j.append(float((b_j - a_ten).abs().max().item()))
                    worst = max(diffs_j)
                    if worst > 0.0:
                        print(f"    visit#{idx:03d} {tag:14s} | max_diff={worst:.6e} | per_tok={[round(x, 6) for x in diffs_j]}", flush=True)
                        shown += 1
                        if shown >= 25:
                            print("    ... (truncated after 25 non-zero visits)", flush=True)
                            break
                if shown == 0:
                    print("    ALL hooked submodules 0.00e+00 BIT-EXACT!", flush=True)

            for h in handles:
                h.remove()
    print(f"\n[Forensic DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
