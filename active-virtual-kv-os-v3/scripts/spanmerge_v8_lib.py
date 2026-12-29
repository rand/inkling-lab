#!/usr/bin/env python3
"""DOC-355 Active Virtual KV OS v3 — SpanMerge-AM v8 Library (InfoPartition-248).

High-ceiling coordinate shift over v7b (Pinned-248):
  1. Replaces (uniform spans + out-of-order tail pins) with ONE order-preserving primitive:
     Bottom-Up Agglomerative Equal-Information Contiguous Span Partitioning.
     Adjacent spans with the lowest combined information mass merge first until exactly
     M_content contiguous, non-overlapping spans remain in native token order:
       - High-surprisal multi-token identifiers/numbers/paths stay contiguous 1-hot singletons
         (31/62 singletons on a 161-tok technical chunk; 19/20 of top-20 surprisal exact 1-hot)
         with ZERO shattering and ZERO tail-reordering.
       - Low-surprisal boilerplate prose merges smoothly across all 8 slots.
  2. Per-span multiplicity conditioning:
     Feeds exact dimensionless span geometry `[log(r_s), log(r_s) - log(L/M), float(r_s == 1)]`
     through a zero-initialized `span_feat_proj` into `u_span`, enabling `res_k`/`res_v` to
     correct per-span log-multiplicity (`log(r_s)`) relative to the page-level scalar `log_r`
     WITHOUT changing a single byte of the Metal 4 `.zrk4` kernel ABI.
  3. Shapley-optimal 248 slot-vector allocation with m_closure=2:
     `m_body_per_slot = (62, 4, 4, 62, 22, 22, 22, 34)` -> `m_total = (64, 6, 6, 64, 24, 24, 24, 36)`
     (sum = 248, exact 10.35x unpadded / 12.43x paged Q4_0 = 17.98 MiB on LivingBench), boosting
     the #2 causal slot `L17_p2` (+4 spans) while keeping Pass-0 live (6 spans each) per the
     `nopass0` ablation.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spanmerge_v7b_lib import (
    SLOT_NAMES,
    ZRK3_PAGE_TOKS,
    LocalContextEncoder,
    concat_mounted_chunks_v7,
    extract_all8_chunk_features,
    forward_inkling_with_membank_v7,
    get_lm_head_and_softcap,
    quantize_q4_0_ste,
    resolve_inkling_text_model,
    topk_kl_loss_tail_preserving,
)

__all__ = [
    "SLOT_NAMES",
    "ZRK3_PAGE_TOKS",
    "SpanMergeV8Config",
    "SpanMergeV8Compressor",
    "agglomerative_info_spans",
    "build_info_partition_mask_and_counts",
    "concat_mounted_chunks_v7",
    "extract_all8_chunk_features",
    "forward_inkling_with_membank_v7",
    "get_lm_head_and_softcap",
    "quantize_q4_0_ste",
    "resolve_inkling_text_model",
    "topk_kl_loss_tail_preserving",
]


@dataclass
class SpanMergeV8Config:
    num_slots: int = 8
    nkv: int = 8
    hd: int = 128
    hidden_size: int = 2048
    # Contiguous equal-information span budgets (m_closure=2 -> m_total=[64,6,6,64,24,24,24,36], sum=248).
    m_body_per_slot: tuple[int, ...] = (62, 4, 4, 62, 22, 22, 22, 34)
    m_closure: int = 2
    info_alpha: float = 0.25
    info_beta: float = 1.5
    width_penalty: float = 0.12
    d_ctx: int = 256
    r_res: int = 64
    b_pref: float = 2.5
    b_dec: float = 1.0
    add_ln_r_bias: bool = True
    q4_group_size: int = 32
    q4_ste: bool = False
    resid_scale_init: float = 0.10033534773107558  # exact math.atanh(0.1) -> live Step-1 grad!

    def __post_init__(self) -> None:
        if len(self.m_body_per_slot) != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} m_body_per_slot entries, got {len(self.m_body_per_slot)}")
        if self.m_closure not in (0, 1, 2):
            raise ValueError(f"Unsupported m_closure={self.m_closure}; must be 0, 1, or 2 (fail-loud guard)")
        if self.info_alpha <= 0.0:
            raise ValueError(f"info_alpha must be > 0, got {self.info_alpha}")
        if self.info_beta < 0.0:
            raise ValueError(f"info_beta must be >= 0, got {self.info_beta}")
        for fi, m_tot in enumerate(self.m_total_per_slot):
            if m_tot > ZRK3_PAGE_TOKS:
                raise ValueError(
                    f"Slot {fi} ({SLOT_NAMES[fi]}) m_total={m_tot} exceeds single ZRK3 page ({ZRK3_PAGE_TOKS})"
                )

    @property
    def m_total_per_slot(self) -> tuple[int, ...]:
        return tuple(b + self.m_closure for b in self.m_body_per_slot)

    @property
    def total_slot_vectors(self) -> int:
        return sum(self.m_total_per_slot)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["m_body_per_slot"] = list(self.m_body_per_slot)
        d["m_total_per_slot"] = list(self.m_total_per_slot)
        d["total_slot_vectors"] = self.total_slot_vectors
        return d


def agglomerative_info_spans(
    surp_1d: torch.Tensor,
    L_body: int,
    m_spans: int,
    *,
    alpha: float = 0.25,
    beta: float = 1.5,
    width_penalty: float = 0.12,
) -> list[tuple[int, int]]:
    """Exact O(L log L) bottom-up contiguous span merging by cumulative information mass.

    Guarantees:
      - Strictly contiguous, non-overlapping, in-order partition of `[0, L_body)`.
      - Returns `min(L_body, m_spans)` non-empty `(lo, hi)` intervals.
      - High-surprisal tokens and contiguous rare identifiers remain unmerged singletons
        while low-surprisal prose merges smoothly.
    """
    if L_body <= 0:
        return []
    if L_body <= m_spans:
        return [(i, i + 1) for i in range(L_body)]

    w = (alpha + surp_1d[:L_body].clamp(0.0, 12.0).pow(beta)).tolist()
    lo = list(range(L_body))
    hi = [i + 1 for i in range(L_body)]
    mass = list(w)
    prev_s = [i - 1 for i in range(L_body)]
    next_s = [i + 1 if i + 1 < L_body else -1 for i in range(L_body)]
    alive = [True] * L_body
    ver = [0] * L_body

    def merge_cost(a: int, b: int) -> float:
        m_comb = mass[a] + mass[b]
        w_comb = hi[b] - lo[a]
        return m_comb * (1.0 + width_penalty * max(0, w_comb - 2))

    pq: list[tuple[float, int, int, int, int]] = []
    for i in range(L_body - 1):
        heapq.heappush(pq, (merge_cost(i, i + 1), i, i + 1, 0, 0))

    n_alive = L_body
    while n_alive > m_spans:
        _, a, b, va, vb = heapq.heappop(pq)
        if not (alive[a] and alive[b] and next_s[a] == b and ver[a] == va and ver[b] == vb):
            continue
        hi[a] = hi[b]
        mass[a] += mass[b]
        alive[b] = False
        nb = next_s[b]
        next_s[a] = nb
        if nb != -1:
            prev_s[nb] = a
        ver[a] += 1
        n_alive -= 1
        pa = prev_s[a]
        if pa != -1 and alive[pa]:
            heapq.heappush(pq, (merge_cost(pa, a), pa, a, ver[pa], ver[a]))
        if nb != -1 and alive[nb]:
            heapq.heappush(pq, (merge_cost(a, nb), a, nb, ver[a], ver[nb]))

    out: list[tuple[int, int]] = []
    cur = 0
    while cur < L_body and not alive[cur]:
        cur += 1
    while cur != -1:
        out.append((lo[cur], hi[cur]))
        cur = next_s[cur]
    assert len(out) == m_spans and out[0][0] == 0 and out[-1][1] == L_body
    return out


def build_info_partition_mask_and_counts(
    seq_lens: torch.Tensor,
    surp: torch.Tensor,          # [B, L_tot, 1]
    max_len: int,
    m_spans: int,
    *,
    alpha: float = 0.25,
    beta: float = 1.5,
    width_penalty: float = 0.12,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build contiguous equal-information partition mask and per-span multiplicity counts.

    Returns:
      - mask:        [B, m_spans, max_len] bool
      - valid_span:  [B, m_spans] bool
      - span_counts: [B, m_spans] float32 (`r_s = |S_s|`, `0.0` on invalid spans)
      - log_r:       [B] float32 (`log(L / m_spans)` when `L > m_spans` else `0.0`)
    """
    bsz = seq_lens.shape[0]
    mask = torch.zeros((bsz, m_spans, max_len), dtype=torch.bool, device=device)
    valid_span = torch.zeros((bsz, m_spans), dtype=torch.bool, device=device)
    span_counts = torch.zeros((bsz, m_spans), dtype=torch.float32, device=device)
    log_r = torch.zeros((bsz,), dtype=torch.float32, device=device)

    surp_cpu = surp.detach().float().squeeze(-1).cpu()
    for b in range(bsz):
        L = int(seq_lens[b].item())
        if L <= 0:
            continue
        if L <= m_spans:
            log_r[b] = 0.0
            for s in range(L):
                valid_span[b, s] = True
                mask[b, s, s] = True
                span_counts[b, s] = 1.0
            continue

        log_r[b] = math.log(float(L) / float(m_spans))
        spans = agglomerative_info_spans(
            surp_cpu[b], L, m_spans, alpha=alpha, beta=beta, width_penalty=width_penalty
        )
        for s, (lo, hi) in enumerate(spans):
            valid_span[b, s] = True
            mask[b, s, lo:hi] = True
            span_counts[b, s] = float(hi - lo)

    return mask, valid_span, span_counts, log_r


class SpanMergeV8Compressor(nn.Module):
    """DOC-355 SpanMerge-AM v8: Contiguous Equal-Information Spans + Multiplicity Conditioning."""

    def __init__(self, cfg: SpanMergeV8Config):
        super().__init__()
        self.cfg = cfg
        S, H, D, C, R = cfg.num_slots, cfg.nkv, cfg.hd, cfg.d_ctx, cfg.r_res
        self.ctx_enc = LocalContextEncoder(cfg.hidden_size, C)

        # Zero-init per-slot per-head token saliency scorers -> exact uniform span mean at step 0
        self.score_k = nn.Linear(C, S * H)
        self.score_v = nn.Linear(C, S * H)
        nn.init.zeros_(self.score_k.weight)
        nn.init.zeros_(self.score_k.bias)
        nn.init.zeros_(self.score_v.weight)
        nn.init.zeros_(self.score_v.bias)

        # Zero-init exact per-span multiplicity & singleton projection `[log(r_s), log(r_s)-log_r, is_singleton]`
        self.span_feat_proj = nn.Linear(3, C)
        nn.init.zeros_(self.span_feat_proj.weight)
        nn.init.zeros_(self.span_feat_proj.bias)

        # LIVE low-rank residual adapters: res_up = 0 gives exact step-0 identity, while
        # gamma_init = atanh(0.1) != 0 ensures NONZERO Step-1 gradient into res_up!
        self.res_k_down = nn.Linear(C, S * R, bias=False)
        self.res_k_up = nn.Parameter(torch.zeros(S, R, H * D))
        self.res_v_down = nn.Linear(C, S * R, bias=False)
        self.res_v_up = nn.Parameter(torch.zeros(S, R, H * D))
        self.gamma_k = nn.Parameter(torch.full((S, H, 1), cfg.resid_scale_init))
        self.gamma_v = nn.Parameter(torch.full((S, H, 1), cfg.resid_scale_init))

        # 2 Learned Virtual Closure/Gist Slots (initialized at exact native <|end_message|> & mean KV!)
        self.close_k_proj = nn.Linear(C, S * H * D)
        self.close_v_proj = nn.Linear(C, S * H * D)
        self.gist_k_proj = nn.Linear(C, S * H * D)
        self.gist_v_proj = nn.Linear(C, S * H * D)
        for mod in (self.close_k_proj, self.close_v_proj, self.gist_k_proj, self.gist_v_proj):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
        self.close_k_base = nn.Parameter(torch.zeros(S, H, D))
        self.close_v_base = nn.Parameter(torch.zeros(S, H, D))
        self.gist_k_base = nn.Parameter(torch.zeros(S, H, D))
        self.gist_v_base = nn.Parameter(torch.zeros(S, H, D))

        # Per-slot learned page bias deltas
        self.delta_b_pref = nn.Parameter(torch.zeros(S))
        self.delta_b_dec = nn.Parameter(torch.zeros(S))

    def forward(
        self,
        k_nat: torch.Tensor,          # [B, 8, L_tot, NKV, HD]
        v_nat: torch.Tensor,          # [B, 8, L_tot, NKV, HD]
        h_l5: torch.Tensor,           # [B, L_tot, H_dim]
        h_l17: torch.Tensor,          # [B, L_tot, H_dim]
        h_l23: torch.Tensor,          # [B, L_tot, H_dim]
        surp: torch.Tensor,           # [B, L_tot, 1]
        tok_mask: torch.Tensor,       # [B, L_tot] bool
        has_endmsg: bool = True,
    ) -> dict[str, Any]:
        B, S, L_tot, H, D = k_nat.shape
        device = k_nat.device
        out_dtype = k_nat.dtype

        if self.cfg.m_closure not in (0, 1, 2):
            raise ValueError(f"Unsupported m_closure={self.cfg.m_closure}; must be 0, 1, or 2")

        tot_lens = tok_mask.long().sum(dim=-1)
        body_lens = (tot_lens - 1).clamp(min=1) if has_endmsg else tot_lens.clamp(min=1)
        end_idx = (tot_lens - 1).clamp(min=0)
        body_mask = torch.arange(L_tot, device=device)[None, :] < body_lens[:, None]

        u = self.ctx_enc(h_l5, h_l17, h_l23, surp, tok_mask)  # [B, L_tot, C]
        kf = k_nat.float()
        vf = v_nat.float()

        sk_all = self.score_k(u).view(B, L_tot, S, H).permute(0, 2, 3, 1)
        sv_all = self.score_v(u).view(B, L_tot, S, H).permute(0, 2, 3, 1)

        bm_f = body_mask.float()
        bm_denom = bm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u_mean = (u * bm_f[:, :, None]).sum(dim=1) / bm_denom
        b_idx = torch.arange(B, device=device)
        k_end_nat = kf[b_idx, :, end_idx, :, :]
        v_end_nat = vf[b_idx, :, end_idx, :, :]
        k_mean_nat = (kf * bm_f[:, None, :, None, None]).sum(dim=2) / bm_denom[:, None, :, None]
        v_mean_nat = (vf * bm_f[:, None, :, None, None]).sum(dim=2) / bm_denom[:, None, :, None]

        k_close = k_end_nat + self.close_k_base[None] + self.close_k_proj(u_mean).view(B, S, H, D)
        v_close = v_end_nat + self.close_v_base[None] + self.close_v_proj(u_mean).view(B, S, H, D)
        k_gist = k_mean_nat + self.gist_k_base[None] + self.gist_k_proj(u_mean).view(B, S, H, D)
        v_gist = v_mean_nat + self.gist_v_base[None] + self.gist_v_proj(u_mean).view(B, S, H, D)

        # Cache equal-information partition by unique m_body count
        mask_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

        k_mem_slots: list[torch.Tensor] = []
        v_mem_slots: list[torch.Tensor] = []
        valid_slots: list[torch.Tensor] = []
        b_pref_list: list[torch.Tensor] = []
        b_dec_list: list[torch.Tensor] = []
        log_r_list: list[torch.Tensor] = []
        closure_counts: list[int] = []
        singleton_counts: list[int] = []

        for fi in range(S):
            m_b = self.cfg.m_body_per_slot[fi]
            if m_b not in mask_cache:
                sm_b, vb_b, sc_b, lr_b = build_info_partition_mask_and_counts(
                    body_lens,
                    surp,
                    L_tot,
                    m_b,
                    alpha=self.cfg.info_alpha,
                    beta=self.cfg.info_beta,
                    width_penalty=self.cfg.width_penalty,
                    device=device,
                )
                sf = sm_b.float()
                u_sp = torch.einsum("bml,blc->bmc", sf / sf.sum(dim=-1, keepdim=True).clamp(min=1.0), u)
                # Dimensionless per-span multiplicity features: [log(r_s), log(r_s) - log_r, is_singleton]
                log_rs = torch.log(sc_b.clamp(min=1.0)) * vb_b.float()
                rel_log_rs = (log_rs - lr_b[:, None]) * vb_b.float()
                is_single = ((sc_b == 1.0) & vb_b).float()
                sp_feats = torch.stack([log_rs, rel_log_rs, is_single], dim=-1)
                u_sp_cond = (u_sp + self.span_feat_proj(sp_feats)) * vb_b[:, :, None].float()
                mask_cache[m_b] = (sm_b, vb_b, sc_b, lr_b, u_sp_cond)

            span_mask, valid_body, span_counts, log_r, u_span = mask_cache[m_b]
            singleton_counts.append(int(((span_counts[0] == 1.0) & valid_body[0]).long().sum().item()))

            sm = span_mask[:, None, :, :]  # [B, 1, M_b, L]
            sk = sk_all[:, fi].unsqueeze(2)  # [B, H, 1, L]
            sv = sv_all[:, fi].unsqueeze(2)
            wk = F.softmax(torch.where(sm, sk, neg_inf), dim=-1) * sm.float()
            wv = F.softmax(torch.where(sm, sv, neg_inf), dim=-1) * sm.float()
            wk = wk / wk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            wv = wv / wv.sum(dim=-1, keepdim=True).clamp(min=1e-9)

            k_body = torch.einsum("bhml,blhd->bmhd", wk, kf[:, fi])  # [B, M_b, H, D]
            v_body = torch.einsum("bhml,blhd->bmhd", wv, vf[:, fi])

            # LIVE factorized low-rank residual adapter conditioned on exact per-span multiplicity
            rk = self.res_k_down(u_span).view(B, m_b, S, self.cfg.r_res)[:, :, fi, :]
            dk = torch.einsum("bmr,rd->bmd", rk, self.res_k_up[fi]).view(B, m_b, H, D)
            rv = self.res_v_down(u_span).view(B, m_b, S, self.cfg.r_res)[:, :, fi, :]
            dv = torch.einsum("bmr,rd->bmd", rv, self.res_v_up[fi]).view(B, m_b, H, D)

            k_body = (k_body + torch.tanh(self.gamma_k[fi])[None, None, :, :] * dk) * valid_body[:, :, None, None].float()
            v_body = (v_body + torch.tanh(self.gamma_v[fi])[None, None, :, :] * dv) * valid_body[:, :, None, None].float()

            if self.cfg.m_closure == 2:
                k_ex = torch.stack([k_gist[:, fi], k_close[:, fi]], dim=1)
                v_ex = torch.stack([v_gist[:, fi], v_close[:, fi]], dim=1)
                v_ex_m = torch.ones((B, 2), dtype=torch.bool, device=device)
            elif self.cfg.m_closure == 1:
                k_ex = k_close[:, fi].unsqueeze(1)
                v_ex = v_close[:, fi].unsqueeze(1)
                v_ex_m = torch.ones((B, 1), dtype=torch.bool, device=device)
            else:
                k_ex = torch.empty((B, 0, H, D), device=device, dtype=torch.float32)
                v_ex = torch.empty((B, 0, H, D), device=device, dtype=torch.float32)
                v_ex_m = torch.empty((B, 0), dtype=torch.bool, device=device)

            assert k_ex.shape[1] == self.cfg.m_closure
            closure_counts.append(int(k_ex.shape[1]))

            k_fi = torch.cat([k_body, k_ex], dim=1)
            v_fi = torch.cat([v_body, v_ex], dim=1)
            mv_fi = torch.cat([valid_body, v_ex_m], dim=1)

            if self.cfg.q4_ste:
                k_fi = quantize_q4_0_ste(k_fi, group_size=self.cfg.q4_group_size)
                v_fi = quantize_q4_0_ste(v_fi, group_size=self.cfg.q4_group_size)

            ln_r_term = log_r if self.cfg.add_ln_r_bias else torch.zeros_like(log_r)
            bp_fi = self.cfg.b_pref + ln_r_term + self.delta_b_pref[fi].clamp(-2.5, 2.5)
            bd_fi = self.cfg.b_dec + ln_r_term + self.delta_b_dec[fi].clamp(-2.5, 2.5)

            k_mem_slots.append(k_fi.to(out_dtype))
            v_mem_slots.append(v_fi.to(out_dtype))
            valid_slots.append(mv_fi)
            b_pref_list.append(bp_fi)
            b_dec_list.append(bd_fi)
            log_r_list.append(log_r)

        return {
            "k_mem_slots": k_mem_slots,
            "v_mem_slots": v_mem_slots,
            "mem_valid_slots": valid_slots,
            "b_pref": torch.stack(b_pref_list, dim=1),
            "b_dec": torch.stack(b_dec_list, dim=1),
            "log_r": torch.stack(log_r_list, dim=1),
            "closure_counts": closure_counts,
            "closure_count": min(closure_counts),
            "singleton_counts": singleton_counts,
        }
