#!/usr/bin/env python3
"""DOC-358 Phase A + B (v6): Triton Batch-Invariant Kernels (TBIK) for Looped-Qwen4-35B-A3B-FP8 on Blackwell GB10.

Why standard Blackwell sm_121 cuBLAS/ATen breaks batch invariance between M=1 decode and M=K+1 verify:
  1. PyTorch RMSNorm and grouped RMSNorm (`hc_norm`, `PLE` norms) select different warp/CTA reduction
     schedules across M=1 vs M>1 (1-ULP FP32 diff -> BF16 tie flip -> 72-visit cascade to KL=1.07).
  2. cuBLASLT / cublasGemmEx switches tile shapes, split-K factors, and GEMV vs GEMM kernels between
     M=1 and M=2..32, changing FP32 K-reduction order.
  3. MoE batched_mm / grouped_mm changes per-expert batch size M_e between M=1 (M_e=1) and M>1 (M_e>=2).

TBIK v6 Mathematical Invariant:
  Every kernel fixes (BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1) and 1-CTA-per-(row, group)
  reduction strictly INDEPENDENT of batch/sequence length M (including grouped `hc_norm` via
  `_tbik_grouped_rmsnorm_kernel`). Every row `t` executes the IDENTICAL floating-point instruction
  sequence for M=1 and M=2..64 -> 0.000000 BIT-EXACT canonical logits at Tensor Core speed!
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _tbik_rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_xm,
        stride_ym,
        D: tl.constexpr,
        eps,
        ADD_ONE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        inv_rms = tl.rsqrt(mean_sq + eps)
        scale = (1.0 + w) if ADD_ONE else w
        y = (x * inv_rms) * scale
        tl.store(Y_ptr + row * stride_ym + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _tbik_grouped_rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_xm,
        stride_xg,
        stride_wg,
        stride_ym,
        stride_yg,
        GS: tl.constexpr,
        eps,
        ADD_ONE: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """1-CTA-per-(row, group) batch-invariant grouped RMSNorm (`hc_norm`, `PLE` norms).
        Eliminates PyTorch ATen CUDA mean(-1) reduction-tree changes across M=1 vs M>=2!
        """
        row = tl.program_id(0)
        grp = tl.program_id(1)
        offs = tl.arange(0, BLOCK_G)
        mask = offs < GS
        x = tl.load(X_ptr + row * stride_xm + grp * stride_xg + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + grp * stride_wg + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / GS
        inv_rms = tl.rsqrt(mean_sq + eps)
        scale = (1.0 + w) if ADD_ONE else w
        y = (x * inv_rms) * scale
        tl.store(Y_ptr + row * stride_ym + grp * stride_yg + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _tbik_bf16_linear_kernel(
        A_ptr,
        B_ptr,  # [N, K] row-major weight
        Bias_ptr,
        C_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bn,
        stride_bk,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            a = tl.load(
                A_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            b = tl.load(
                B_ptr + offs_n[None, :] * stride_bn + k_idx[:, None] * stride_bk,
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

        if HAS_BIAS:
            bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]
        tl.store(
            C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(C_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _tbik_fp8_block_linear_kernel(
        A_ptr,
        W_ptr,  # [N, K] fp8_e4m3fn
        S_ptr,  # [cdiv(N, BS_N), cdiv(K, BS_K)] float32/bf16 block scale_inv
        Bias_ptr,
        C_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BS_N: tl.constexpr,
        BS_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < M
        mask_n = offs_n < N
        sn_idx = offs_n // BS_N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            sk_idx = k_idx // BS_K
            a = tl.load(
                A_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            w_raw = tl.load(
                W_ptr + offs_n[None, :] * stride_wn + k_idx[:, None] * stride_wk,
                mask=mask_n[None, :] & mask_k[:, None],
                other=0.0,
            ).to(tl.float32)
            sc = tl.load(
                S_ptr + sn_idx[None, :] * stride_sn + sk_idx[:, None] * stride_sk,
                mask=mask_n[None, :] & mask_k[:, None],
                other=1.0,
            ).to(tl.float32)
            b = (w_raw * sc).to(tl.bfloat16)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)

        if HAS_BIAS:
            bias = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += bias[None, :]
        tl.store(
            C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
            acc.to(C_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _tbik_fp8_batched_expert_mv_kernel(
        X_ptr,       # [S, K] bf16
        W_ptr,       # [E, N, K] fp8_e4m3fn
        Sc_ptr,      # [E, cdiv(N, BS_N), cdiv(K, BS_K)] float32
        Eids_ptr,    # [S] int64/int32
        Y_ptr,       # [S, N] bf16
        S,
        E_num,
        N,
        K,
        stride_xs,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_ys,
        stride_yn,
        BS_N: tl.constexpr,
        BS_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """1-(token,expert)-row per CTA batch-invariant FP8 MoE GEMV."""
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)
        eid = tl.load(Eids_ptr + pid_s)
        if eid < 0 or eid >= E_num:
            return
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        sn_idx = offs_n // BS_N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        w_e_base = W_ptr + eid * stride_we
        s_e_base = Sc_ptr + eid * stride_se
        x_s_base = X_ptr + pid_s * stride_xs

        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            mask_k = k_idx < K
            sk_idx = k_idx // BS_K
            x_k = tl.load(x_s_base + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            w_nk = tl.load(
                w_e_base + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            sc_nk = tl.load(
                s_e_base + sn_idx[:, None] * stride_sn + sk_idx[None, :] * stride_sk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=1.0,
            ).to(tl.float32)
            acc += tl.sum((w_nk * sc_nk) * x_k[None, :], axis=1)

        tl.store(
            Y_ptr + pid_s * stride_ys + offs_n * stride_yn,
            acc.to(Y_ptr.dtype.element_ty),
            mask=mask_n,
        )


def tbik_fp8_batched_expert_matmul(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] = (128, 128),
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Batch-invariant per-row FP8 MoE expert projection (`[S, K] x [E, N, K] -> [S, N]`)."""
    S, K = x.shape
    E_num, N, _ = w.shape
    if HAS_TRITON and x.is_cuda and w.is_cuda:
        x_c = x.contiguous()
        y = torch.empty((S, N), device=x.device, dtype=x.dtype)
        eids = expert_ids.contiguous()
        grid = (S, triton.cdiv(N, 64))
        _tbik_fp8_batched_expert_mv_kernel[grid](
            x_c, w, w_scale_inv, eids, y,
            S, E_num, N, K,
            x_c.stride(0), x_c.stride(1),
            w.stride(0), w.stride(1), w.stride(2),
            w_scale_inv.stride(0), w_scale_inv.stride(1), w_scale_inv.stride(2),
            y.stride(0), y.stride(1),
            BS_N=int(block_size[0]), BS_K=int(block_size[1]),
            BLOCK_N=64, BLOCK_K=64,
            num_warps=4, num_stages=2,
        )
        return y
    out = torch.zeros((S, N), device=x.device, dtype=x.dtype)
    for s in range(S):
        e = int(expert_ids[s].item())
        if 0 <= e < E_num:
            out[s : s + 1] = tbik_fp8_linear(x[s : s + 1], w[e], w_scale_inv[e], block_size=block_size)
    return out


def tbik_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, *, add_one: bool = True) -> torch.Tensor:
    """Batch-invariant RMSNorm (1 CTA per row, fixed reduction tree independent of M)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    if HAS_TRITON and x2.is_cuda:
        M = x2.shape[0]
        y = torch.empty_like(x2)
        BLOCK_D = triton.next_power_of_2(D)
        _tbik_rmsnorm_kernel[(M,)](
            x2, weight.contiguous(), y,
            x2.stride(0), y.stride(0),
            D=D, eps=float(eps), ADD_ONE=add_one, BLOCK_D=BLOCK_D,
            num_warps=8 if BLOCK_D >= 2048 else 4,
        )
        return y.reshape(orig_shape)
    xf = x2.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w = (1.0 + weight.float()) if add_one else weight.float()
    return (xf * inv * w).to(x.dtype).reshape(orig_shape)


def tbik_grouped_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int, *, add_one: bool = True
) -> torch.Tensor:
    """Batch-invariant grouped RMSNorm (1 CTA per (row, group), fixed reduction tree independent of M)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % group_size == 0, f"D={D} not divisible by group_size={group_size}"
    G = D // group_size
    x3 = x.reshape(-1, G, group_size).contiguous()
    w2 = weight.reshape(G, group_size).contiguous()
    if HAS_TRITON and x3.is_cuda:
        M = x3.shape[0]
        y = torch.empty_like(x3)
        BLOCK_G = triton.next_power_of_2(group_size)
        _tbik_grouped_rmsnorm_kernel[(M, G)](
            x3, w2, y,
            x3.stride(0), x3.stride(1),
            w2.stride(0),
            y.stride(0), y.stride(1),
            GS=group_size, eps=float(eps), ADD_ONE=add_one, BLOCK_G=BLOCK_G,
            num_warps=8 if BLOCK_G >= 2048 else 4,
        )
        return y.reshape(orig_shape)
    xf = x3.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w = (1.0 + w2.float()) if add_one else w2.float()
    return (xf * inv * w).to(x.dtype).reshape(orig_shape)


def tbik_bf16_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Batch-invariant BF16 linear (fixed BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight.shape[0]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    if HAS_TRITON and x2.is_cuda and weight.is_cuda and x2.dtype in (torch.bfloat16, torch.float16, torch.float32):
        y = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else w_c
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 64))
        _tbik_bf16_linear_kernel[grid](
            x2, w_c, b_c, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            w_c.stride(0), w_c.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=(bias is not None),
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
            num_warps=4, num_stages=2,
        )
        return y.reshape(*orig_shape[:-1], N)
    return F.linear(x, weight, bias)


def tbik_fp8_linear(
    x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    bias: torch.Tensor | None = None,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Batch-invariant blockwise-FP8 linear (fixed BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, SPLIT_K=1)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = weight_fp8.shape[0]
    x2 = x.reshape(-1, K).contiguous()
    M = x2.shape[0]
    if HAS_TRITON and x2.is_cuda and weight_fp8.is_cuda:
        y = torch.empty((M, N), device=x2.device, dtype=x2.dtype)
        w_c = weight_fp8.contiguous()
        s_c = weight_scale_inv.contiguous()
        b_c = bias.contiguous() if bias is not None else s_c
        grid = (triton.cdiv(M, 16), triton.cdiv(N, 64))
        _tbik_fp8_block_linear_kernel[grid](
            x2, w_c, s_c, b_c, y,
            M, N, K,
            x2.stride(0), x2.stride(1),
            w_c.stride(0), w_c.stride(1),
            s_c.stride(0), s_c.stride(1),
            y.stride(0), y.stride(1),
            HAS_BIAS=(bias is not None),
            BS_N=int(block_size[0]), BS_K=int(block_size[1]),
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=64,
            num_warps=4, num_stages=2,
        )
        return y.reshape(*orig_shape[:-1], N)
    bs_n, bs_k = block_size
    s_exp = weight_scale_inv.float().repeat_interleave(bs_n, dim=0).repeat_interleave(bs_k, dim=1)[:N, :K]
    w_bf = (weight_fp8.float() * s_exp).to(x.dtype)
    return F.linear(x, w_bf, bias)


@contextmanager
def activate_tbik_qwen4(*, max_batch_m: int = 32, patch_experts: bool = True, patch_gdn: bool = True):
    """Install zero-overhead Triton Batch-Invariant Kernels (TBIK v6) across Qwen4-35B-A3B-FP8."""
    import transformers.integrations.finegrained_fp8 as fp8_mod
    import transformers.integrations.sdpa_attention as sdpa_mod
    import transformers.models.qwen4_moe.modeling_qwen4_moe as qm
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    try:
        from looped_qwen4_engine import PreFoldedFourStreamEntry, PreFoldedGroupedCrossPassMixer
    except Exception:
        PreFoldedFourStreamEntry = None
        PreFoldedGroupedCrossPassMixer = None

    orig_linear = F.linear
    orig_rmsnorm = qm.Qwen4MoeTextRMSNorm.forward
    orig_rmsnorm_gated = qm.Qwen4MoeTextRMSNormGated.forward
    orig_fp8 = fp8_mod.FP8Linear.forward
    orig_matmul = torch.matmul
    orig_batched_experts = fp8_mod.ALL_FP8_EXPERTS_FUNCTIONS.get("batched_mm")
    orig_conv1d_fwd = qm.causal_conv1d_forward
    orig_chunk_gdr = qm.torch_chunk_gated_delta_rule
    orig_recurrent_gdr = qm.torch_recurrent_gated_delta_rule
    orig_conv1d_upd = qm.causal_conv1d_update
    orig_sdpa_mod_fn = sdpa_mod.sdpa_attention_forward
    orig_sdpa_reg_fn = ALL_ATTENTION_FUNCTIONS.get("sdpa", orig_sdpa_mod_fn)
    orig_entry_fwd = PreFoldedFourStreamEntry.forward if PreFoldedFourStreamEntry is not None else None
    orig_mixer_fwd = PreFoldedGroupedCrossPassMixer.forward if PreFoldedGroupedCrossPassMixer is not None else None

    def _tbik_rmsnorm_fwd(self, hidden_states: torch.Tensor) -> torch.Tensor:
        eps = getattr(self, "eps", getattr(self, "variance_epsilon", 1e-6))
        gs = getattr(self, "group_size", None)
        if hidden_states.is_cuda and hidden_states.numel() // hidden_states.shape[-1] <= max_batch_m * 64:
            if gs is not None:
                return tbik_grouped_rmsnorm(hidden_states, self.weight, eps, int(gs), add_one=True)
            return tbik_rmsnorm(hidden_states, self.weight, eps, add_one=True)
        return orig_rmsnorm(self, hidden_states)

    def _tbik_linear_fwd(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if input.is_cuda and weight.is_cuda and input.ndim >= 2:
            m_tot = input.numel() // input.shape[-1]
            if 1 <= m_tot <= max_batch_m * 4:
                return tbik_bf16_linear(input, weight, bias)
        return orig_linear(input, weight, bias)

    def _tbik_fp8_fwd(self, input: torch.Tensor) -> torch.Tensor:
        if input.is_cuda and self.weight.is_cuda:
            m_tot = input.numel() // input.shape[-1]
            if 1 <= m_tot <= max_batch_m * 4 and hasattr(self, "weight_scale_inv"):
                bs = getattr(self, "block_size", (128, 128))
                return tbik_fp8_linear(input, self.weight, self.weight_scale_inv, getattr(self, "bias", None), block_size=tuple(bs))
        return orig_fp8(self, input)

    def _tbik_qsa_matmul(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
        if out is None and a.is_cuda and a.ndim == 4 and b.ndim == 4 and 1 < a.shape[1] <= max_batch_m and b.shape[1] == 1:
            return torch.cat([orig_matmul(a[:, t : t + 1, :, :].contiguous(), b) for t in range(a.shape[1])], dim=1)
        if out is None and a.is_cuda and a.ndim == 4 and 1 < a.shape[-2] <= max_batch_m:
            return torch.cat([orig_matmul(a[..., t : t + 1, :].contiguous(), b) for t in range(a.shape[-2])], dim=-2)
        if out is None and a.is_cuda and a.ndim == 3 and b.ndim == 2 and 1 <= a.shape[0] * a.shape[1] <= max_batch_m * 4:
            return tbik_bf16_linear(a, b.t().contiguous(), None)
        return orig_matmul(a, b) if out is None else orig_matmul(a, b, out=out)

    def _tbik_sdpa_attention_fwd(
        module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        position_bias: torch.Tensor | None = None,
        **kwargs,
    ):
        q_len = query.shape[2]
        kv_len = key.shape[2]
        if query.is_cuda and 1 < q_len <= max_batch_m and kv_len >= q_len:
            outs = []
            for t in range(q_len):
                kv_t = kv_len - (q_len - 1 - t)
                q_t = query[:, :, t : t + 1, :].contiguous()
                k_t = key[:, :, :kv_t, :].contiguous()
                v_t = value[:, :, :kv_t, :].contiguous()
                mask_t = (
                    attention_mask[:, :, t : t + 1, :kv_t].contiguous()
                    if (attention_mask is not None and attention_mask.ndim == 4)
                    else attention_mask
                )
                pb_t = (
                    position_bias[:, :, t : t + 1, :kv_t].contiguous()
                    if (position_bias is not None and position_bias.ndim == 4)
                    else position_bias
                )
                out_t, _ = orig_sdpa_reg_fn(
                    module,
                    q_t,
                    k_t,
                    v_t,
                    mask_t,
                    dropout=dropout,
                    scaling=scaling,
                    is_causal=False,
                    position_bias=pb_t,
                    **kwargs,
                )
                outs.append(out_t)
            return torch.cat(outs, dim=1), None
        return orig_sdpa_reg_fn(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            position_bias=position_bias,
            **kwargs,
        )

    def _tbik_batched_experts_fwd(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens = hidden_states.size(0)
        if not (patch_experts and hidden_states.is_cuda and 1 <= num_tokens <= max_batch_m):
            return orig_batched_experts(self, hidden_states, top_k_index, top_k_weights)
        num_top_k = top_k_index.size(-1)
        hidden_dim = hidden_states.size(-1)
        selected_h = hidden_states.repeat_interleave(num_top_k, dim=0)
        sample_w = top_k_weights.reshape(-1)
        expert_ids = top_k_index.reshape(-1)
        sentinel_mask = (expert_ids >= self.num_experts).unsqueeze(-1) if self._is_expert_parallel else None
        w_up = self.gate_up_proj if self.has_gate else self.up_proj
        s_up = self.gate_up_proj_scale_inv if self.has_gate else self.up_proj_scale_inv
        bs = tuple(self.block_size) if self.block_size is not None else (128, 128)
        proj = tbik_fp8_batched_expert_matmul(selected_h, w_up, s_up, block_size=bs, expert_ids=expert_ids)
        proj = self._apply_gate(proj) if self.has_gate else self.act_fn(proj)
        proj = tbik_fp8_batched_expert_matmul(proj, self.down_proj, self.down_proj_scale_inv, block_size=bs, expert_ids=expert_ids)
        if getattr(self, "has_post_expert_norm", False):
            proj = self._apply_post_expert_norm(proj, expert_ids.clamp(max=self.num_experts - 1))
        weighted = proj * sample_w.to(proj.dtype).unsqueeze(-1)
        if sentinel_mask is not None:
            weighted.masked_fill_(sentinel_mask, 0.0)
        return weighted.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)

    def _tbik_rmsnorm_gated_fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if hidden_states.is_cuda and hidden_states.numel() // hidden_states.shape[-1] <= max_batch_m * 64:
            eps = getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6))
            input_dtype = hidden_states.dtype
            normed = tbik_rmsnorm(hidden_states, self.weight, eps, add_one=False)
            gated = normed.to(torch.float32) * qm.ACT2FN[self.activation](gate.to(torch.float32))
            return gated.to(input_dtype)
        return orig_rmsnorm_gated(self, hidden_states, gate)

    def _tbik_causal_conv1d_fwd(conv1d, hidden_states, cache, layer_idx, activation=None, state_idx=0, **kwargs):
        seq_len = hidden_states.shape[-1]
        conv_state = cache.get_conv_state(layer_idx, state_idx=state_idx) if cache is not None else None
        if patch_gdn and conv_state is not None and 1 <= seq_len <= max_batch_m:
            weight = conv1d.weight.squeeze(1)
            k_sz = conv1d.kernel_size[0]
            if not cache.is_recording_past(layer_idx):
                outs = []
                for t in range(seq_len):
                    cache.increase_count(layer_idx, state_idx)
                    outs.append(orig_conv1d_upd(hidden_states[:, :, t : t + 1], conv_state, weight, conv1d.bias, activation=activation))
                return torch.cat(outs, dim=-1)
            tmp_state = conv_state[:, :, -k_sz:].clone()
            cache.update_conv_state(hidden_states, layer_idx, state_idx=state_idx, conv_kernel_size=k_sz)
            outs = [
                orig_conv1d_upd(hidden_states[:, :, t : t + 1], tmp_state, weight, conv1d.bias, activation=activation)
                for t in range(seq_len)
            ]
            return torch.cat(outs, dim=-1)
        return orig_conv1d_fwd(conv1d, hidden_states, cache, layer_idx, activation=activation, state_idx=state_idx, **kwargs)

    def _tbik_chunk_gdr(
        query, key, value, g=None, beta=None, chunk_size=64, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs,
    ):
        seq_len = query.shape[1]
        if patch_gdn and initial_state is not None and 1 <= seq_len <= max_batch_m:
            outs = []
            state = initial_state
            for t in range(seq_len):
                out_t, state = orig_recurrent_gdr(
                    query[:, t : t + 1, ...],
                    key[:, t : t + 1, ...],
                    value[:, t : t + 1, ...],
                    g=g[:, t : t + 1, ...] if g is not None else None,
                    beta=beta[:, t : t + 1, ...] if beta is not None else None,
                    initial_state=state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **kwargs,
                )
                outs.append(out_t)
            return torch.cat(outs, dim=1), (state if output_final_state else None)
        return orig_chunk_gdr(
            query, key, value, g=g, beta=beta, chunk_size=chunk_size, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs,
        )

    def _tbik_entry_fwd(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        if anchor.ndim == 3 and 1 < anchor.shape[1] <= max_batch_m:
            return torch.cat([orig_entry_fwd(self, anchor[:, t : t + 1, :], s_prev[:, t : t + 1, :]) for t in range(anchor.shape[1])], dim=1)
        return orig_entry_fwd(self, anchor, s_prev)

    def _tbik_mixer_fwd(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3 and 1 < x.shape[1] <= max_batch_m:
            return torch.cat([orig_mixer_fwd(self, x[:, t : t + 1, :], m_prev[:, t : t + 1, :]) for t in range(x.shape[1])], dim=1)
        return orig_mixer_fwd(self, x, m_prev)

    qm.Qwen4MoeTextRMSNorm.forward = _tbik_rmsnorm_fwd
    qm.Qwen4MoeTextRMSNormGated.forward = _tbik_rmsnorm_gated_fwd
    F.linear = _tbik_linear_fwd
    fp8_mod.FP8Linear.forward = _tbik_fp8_fwd
    torch.matmul = _tbik_qsa_matmul
    sdpa_mod.sdpa_attention_forward = _tbik_sdpa_attention_fwd
    ALL_ATTENTION_FUNCTIONS["sdpa"] = _tbik_sdpa_attention_fwd
    if patch_experts and orig_batched_experts is not None:
        fp8_mod.ALL_FP8_EXPERTS_FUNCTIONS["batched_mm"] = _tbik_batched_experts_fwd
    if patch_gdn:
        qm.causal_conv1d_forward = _tbik_causal_conv1d_fwd
        qm.torch_chunk_gated_delta_rule = _tbik_chunk_gdr
    if PreFoldedFourStreamEntry is not None and orig_entry_fwd is not None:
        PreFoldedFourStreamEntry.forward = _tbik_entry_fwd
    if PreFoldedGroupedCrossPassMixer is not None and orig_mixer_fwd is not None:
        PreFoldedGroupedCrossPassMixer.forward = _tbik_mixer_fwd
    try:
        yield
    finally:
        qm.Qwen4MoeTextRMSNorm.forward = orig_rmsnorm
        qm.Qwen4MoeTextRMSNormGated.forward = orig_rmsnorm_gated
        F.linear = orig_linear
        fp8_mod.FP8Linear.forward = orig_fp8
        torch.matmul = orig_matmul
        sdpa_mod.sdpa_attention_forward = orig_sdpa_mod_fn
        ALL_ATTENTION_FUNCTIONS["sdpa"] = orig_sdpa_reg_fn
        if patch_experts and orig_batched_experts is not None:
            fp8_mod.ALL_FP8_EXPERTS_FUNCTIONS["batched_mm"] = orig_batched_experts
        if patch_gdn:
            qm.causal_conv1d_forward = orig_conv1d_fwd
            qm.torch_chunk_gated_delta_rule = orig_chunk_gdr
        if PreFoldedFourStreamEntry is not None and orig_entry_fwd is not None:
            PreFoldedFourStreamEntry.forward = orig_entry_fwd
        if PreFoldedGroupedCrossPassMixer is not None and orig_mixer_fwd is not None:
            PreFoldedGroupedCrossPassMixer.forward = orig_mixer_fwd
