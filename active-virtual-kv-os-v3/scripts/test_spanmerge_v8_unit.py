#!/usr/bin/env python3
"""Unit tests for SpanMerge-AM v8 (InfoPartition-248) math, invariants, and Step-1 live gradients."""
from __future__ import annotations

import math
import torch
import spanmerge_v8_lib as sm8


def test_config_invariants() -> None:
    cfg = sm8.SpanMergeV8Config()
    assert cfg.m_total_per_slot == (64, 6, 6, 64, 24, 24, 24, 36)
    assert cfg.total_slot_vectors == 248
    assert max(cfg.m_total_per_slot) <= sm8.ZRK3_PAGE_TOKS

    # Fail-loud guards
    try:
        sm8.SpanMergeV8Config(m_closure=8)
        raise AssertionError("Expected ValueError for m_closure=8")
    except ValueError:
        pass
    try:
        sm8.SpanMergeV8Config(m_body_per_slot=(63, 4, 4, 62, 22, 22, 22, 34), m_closure=2)
        raise AssertionError("Expected ValueError for slot > ZRK3_PAGE_TOKS")
    except ValueError:
        pass


def test_agglomerative_contiguous_partition_and_singletons() -> None:
    torch.manual_seed(42)
    L = 160
    M = 62
    surp = torch.full((L,), 0.4)
    # Plant a contiguous 5-token rare identifier at [40..45) and a 4-token number at [100..104)
    surp[40:45] = 8.5
    surp[100:104] = 9.0
    spans = sm8.agglomerative_info_spans(surp, L, M)
    assert len(spans) == M
    assert spans[0][0] == 0 and spans[-1][1] == L
    for i in range(len(spans) - 1):
        assert spans[i][1] == spans[i + 1][0], f"Discontinuity at {i}: {spans[i]} -> {spans[i+1]}"
        assert spans[i][1] > spans[i][0]
    # Every planted high-surprisal token in both multi-token identifiers must remain an EXACT 1-hot singleton in order!
    span_set = set(spans)
    for t in list(range(40, 45)) + list(range(100, 104)):
        assert (t, t + 1) in span_set, f"High-surprisal token {t} was merged instead of kept contiguous 1-hot!"


def test_forward_step0_identity_and_live_gradients() -> None:
    torch.manual_seed(7)
    cfg = sm8.SpanMergeV8Config(hidden_size=64, nkv=2, hd=32, d_ctx=32, r_res=8, q4_group_size=32)
    comp = sm8.SpanMergeV8Compressor(cfg)
    B, L = 2, 120
    k_nat = torch.randn(B, 8, L, 2, 32)
    v_nat = torch.randn(B, 8, L, 2, 32)
    h = torch.randn(B, L, 64)
    surp = torch.rand(B, L, 1) * 6.0
    mask = torch.ones(B, L, dtype=torch.bool)

    out = comp(k_nat, v_nat, h, h, h, surp, mask, has_endmsg=True)
    assert out["closure_count"] == 2
    assert len(out["k_mem_slots"]) == 8
    for fi, m_tot in enumerate(cfg.m_total_per_slot):
        assert out["k_mem_slots"][fi].shape == (B, m_tot, 2, 32)
        assert out["mem_valid_slots"][fi].all().item()

    # Verify Step-0 closure exact identity: last slot == k_nat[:, :, -1]
    for fi in range(8):
        diff_close = (out["k_mem_slots"][fi][:, -1] - k_nat[:, fi, -1]).abs().max().item()
        assert diff_close < 1e-5, f"Step-0 closure drift {diff_close}"

    # Verify live Step-1 gradients into res_k_up, res_v_up, close/gist, and span_feat_proj (after 1 step)
    loss = sum(k.pow(2).mean() + v.pow(2).mean() for k, v in zip(out["k_mem_slots"], out["v_mem_slots"]))
    loss.backward()
    assert comp.res_k_up.grad is not None and comp.res_k_up.grad.abs().max().item() > 1e-6
    assert comp.res_v_up.grad is not None and comp.res_v_up.grad.abs().max().item() > 1e-6
    assert comp.close_k_proj.weight.grad is not None and comp.close_k_proj.weight.grad.abs().max().item() > 1e-6
    # Step 2 check: once res_k_up is non-zero, span_feat_proj must receive non-zero grad!
    with torch.no_grad():
        comp.res_k_up.add_(0.01)
    comp.zero_grad(set_to_none=True)
    out2 = comp(k_nat, v_nat, h, h, h, surp, mask, has_endmsg=True)
    loss2 = sum(k.pow(2).mean() + v.pow(2).mean() for k, v in zip(out2["k_mem_slots"], out2["v_mem_slots"]))
    loss2.backward()
    assert comp.span_feat_proj.weight.grad is not None and comp.span_feat_proj.weight.grad.abs().max().item() > 1e-6
    print("ALL SpanMerge-AM v8 unit tests PASSED!")


if __name__ == "__main__":
    test_config_invariants()
    test_agglomerative_contiguous_partition_and_singletons()
    test_forward_step0_identity_and_live_gradients()
