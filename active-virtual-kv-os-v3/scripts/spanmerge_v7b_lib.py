#!/usr/bin/env python3
"""DOC-355 Active Virtual KV OS v3 — SpanMerge-AM v7b Library (`$0` Local GB10 Training + Metal 4 Native).

Upgrades over SpanMerge-AM v7 (`Shapley-248`):
  1. Fail-loud Closure/Gist Anchors (`m_closure in {0, 1, 2}`, default `2`):
       Fixes the v7 bug where `m_closure=8` silently fell into `else: empty(0)`, dropping all
       chunk gist + `<|end_message|>` closure anchors! Raises `ValueError` for unsupported
       values and exposes `closure_count` for fail-loud step-0 assertions on every page.
  2. Strict Disjoint Spans (`overlap_pad=0`):
       Eliminates the 7-8 token window smearing that corrupted adjacent subtokens on dense prose
       (`d1-2B -> d1B-2`, `307,200 -> 307`, `.zrk -> .ipm`).
  3. Surprisal-Pinned Unmerged Verbatim Slots (`m_pins_per_slot`):
       Allocates top-surprisal body tokens to exact 1-hot unmerged KV slots (zero averaging with
       neighboring English prose!) while partitioning the remaining tokens into disjoint body spans.
       Default budget `[46+16+2, 6+0+2, 6+0+2, 46+16+2, 22+0+2, 22+0+2, 22+0+2, 26+4+2]`
       = `[64, 8, 8, 64, 24, 24, 24, 32]` -> sum = `248` slot-vectors (`10.35x` unpadded / `12.43x`
       paged Q4_0, matching v7's exact 17.98 MiB byte budget while keeping every slot <= 64 = ZRK3_PAGE_TOKS!).
  4. Retains all v7 foundations: live low-rank residuals (`r_res=64`, `gamma_init=atanh(0.1)`),
       exact 33rd-bucket tail-preserving KL, true `K=2` per-chunk per-slot biases, and exact f32 export.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SLOT_NAMES = (
    "L5_prelude",
    "L11_p0",
    "L17_p0",
    "L23_coda",
    "L11_p1",
    "L17_p1",
    "L11_p2",
    "L17_p2",
)

ZRK3_PAGE_TOKS = 64


@dataclass
class SpanMergeV7bConfig:
    num_slots: int = 8
    nkv: int = 8
    hd: int = 128
    hidden_size: int = 2048
    # Per-slot disjoint body span budgets + unmerged high-surprisal verbatim pin budgets.
    # With m_closure=2 on all 8 slots:
    #   m_total_per_slot = (64, 8, 8, 64, 24, 24, 24, 32) -> sum = 248 (10.35x unpadded Q4_0!).
    m_body_per_slot: tuple[int, ...] = (46, 6, 6, 46, 22, 22, 22, 26)
    m_pins_per_slot: tuple[int, ...] = (16, 0, 0, 16, 0, 0, 0, 4)
    m_closure: int = 2
    d_ctx: int = 256
    r_res: int = 64
    overlap_pad: int = 0
    b_pref: float = 2.5
    b_dec: float = 1.0
    add_ln_r_bias: bool = True
    q4_group_size: int = 32
    q4_ste: bool = False
    resid_scale_init: float = 0.10033534773107558  # exact math.atanh(0.1) -> live Step-1 grad!

    def __post_init__(self) -> None:
        if len(self.m_body_per_slot) != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} m_body_per_slot entries, got {len(self.m_body_per_slot)}")
        if len(self.m_pins_per_slot) != self.num_slots:
            raise ValueError(f"Expected {self.num_slots} m_pins_per_slot entries, got {len(self.m_pins_per_slot)}")
        if self.m_closure not in (0, 1, 2):
            raise ValueError(f"Unsupported m_closure={self.m_closure}; must be 0, 1, or 2 (fail-loud guard)")
        if self.overlap_pad < 0:
            raise ValueError(f"overlap_pad must be >= 0, got {self.overlap_pad}")
        for fi, m_tot in enumerate(self.m_total_per_slot):
            if m_tot > ZRK3_PAGE_TOKS:
                raise ValueError(
                    f"Slot {fi} ({SLOT_NAMES[fi]}) m_total={m_tot} exceeds single ZRK3 page ({ZRK3_PAGE_TOKS})"
                )

    @property
    def m_content_per_slot(self) -> tuple[int, ...]:
        return tuple(b + p for b, p in zip(self.m_body_per_slot, self.m_pins_per_slot))

    @property
    def m_total_per_slot(self) -> tuple[int, ...]:
        return tuple(b + p + self.m_closure for b, p in zip(self.m_body_per_slot, self.m_pins_per_slot))

    @property
    def total_slot_vectors(self) -> int:
        return sum(self.m_total_per_slot)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["m_body_per_slot"] = list(self.m_body_per_slot)
        d["m_pins_per_slot"] = list(self.m_pins_per_slot)
        d["m_content_per_slot"] = list(self.m_content_per_slot)
        d["m_total_per_slot"] = list(self.m_total_per_slot)
        d["total_slot_vectors"] = self.total_slot_vectors
        return d


def quantize_q4_0_ste(x: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Exact group-32 symmetric Q4_0 [-7, 7] quantizer with straight-through estimator."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float()
    assert orig_shape[-1] % group_size == 0
    xg = xf.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(xg / scale), -7.0, 7.0)
    deq = (q * scale).reshape(orig_shape)
    deq = torch.where(amax.expand_as(xg).reshape(orig_shape) > 0.0, deq, torch.zeros_like(deq))
    out = xf + (deq - xf).detach()
    return out.to(orig_dtype)


def build_pinned_span_mask_and_counts(
    seq_lens: torch.Tensor,
    surp: torch.Tensor,         # [B, L_tot, 1]
    max_len: int,
    m_body: int,
    m_pins: int,
    overlap_pad: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `[B, m_body + m_pins, max_len]` partition mask combining disjoint spans + 1-hot verbatim pins.

    - If `L <= m_body + m_pins`: exact 1:1 unmerged identity for all `0..L-1` tokens (`log_r = 0`).
    - If `L > m_body + m_pins`:
        1. Picks the `m_pins` highest-surprisal body tokens `0..L-1` (sorted ascending) and gives each
           a 1-hot row at positions `[m_body .. m_body + m_pins)`.
        2. Partitions the remaining `L_rem = L - m_pins` tokens into `m_body` spans at `[0 .. m_body)`
           with `overlap_pad` (strictly disjoint partition of all `L` tokens when `overlap_pad == 0`).
        3. Sets `log_r = log(L / (m_body + m_pins))`.
    """
    bsz = seq_lens.shape[0]
    m_content = m_body + m_pins
    mask = torch.zeros((bsz, m_content, max_len), dtype=torch.bool, device=device)
    valid_span = torch.zeros((bsz, m_content), dtype=torch.bool, device=device)
    log_r = torch.zeros((bsz,), dtype=torch.float32, device=device)

    surp_cpu = surp.detach().float().squeeze(-1).cpu()
    for b in range(bsz):
        L = int(seq_lens[b].item())
        if L <= 0:
            continue
        if L <= m_content:
            log_r[b] = 0.0
            for s in range(L):
                valid_span[b, s] = True
                mask[b, s, s] = True
            continue

        log_r[b] = math.log(float(L) / float(m_content))
        if m_pins > 0:
            s_vals = surp_cpu[b, :L]
            top_idx = torch.topk(s_vals, k=m_pins, largest=True, sorted=False).indices.tolist()
            pin_set = set(top_idx)
            pin_sorted = sorted(top_idx)
            rem_idx = [t for t in range(L) if t not in pin_set]
            for j, t in enumerate(pin_sorted):
                valid_span[b, m_body + j] = True
                mask[b, m_body + j, t] = True
        else:
            rem_idx = list(range(L))

        L_rem = len(rem_idx)
        if L_rem <= m_body:
            for s, t in enumerate(rem_idx):
                valid_span[b, s] = True
                mask[b, s, t] = True
        else:
            for s in range(m_body):
                valid_span[b, s] = True
                base_lo = (s * L_rem) // m_body
                base_hi = max(base_lo + 1, ((s + 1) * L_rem) // m_body)
                lo = max(0, base_lo - overlap_pad)
                hi = min(L_rem, base_hi + overlap_pad)
                for r_i in range(lo, hi):
                    mask[b, s, rem_idx[r_i]] = True

    return mask, valid_span, log_r


class LocalContextEncoder(nn.Module):
    def __init__(self, hidden_size: int, d_ctx: int):
        super().__init__()
        self.norm_l5 = nn.LayerNorm(hidden_size)
        self.norm_l17 = nn.LayerNorm(hidden_size)
        self.norm_l23 = nn.LayerNorm(hidden_size)
        self.proj_l5 = nn.Linear(hidden_size, d_ctx, bias=False)
        self.proj_l17 = nn.Linear(hidden_size, d_ctx, bias=False)
        self.proj_l23 = nn.Linear(hidden_size, d_ctx, bias=False)
        self.proj_surp = nn.Linear(2, d_ctx)
        self.conv1 = nn.Conv1d(d_ctx, d_ctx, kernel_size=3, padding=1, groups=4)
        self.conv2 = nn.Conv1d(d_ctx, d_ctx, kernel_size=3, padding=2, dilation=2, groups=4)
        self.norm_out = nn.LayerNorm(d_ctx)

    def forward(self, h_l5, h_l17, h_l23, surp, tok_mask) -> torch.Tensor:
        sf = surp.float().clamp(0.0, 20.0)
        s_feat = torch.cat([torch.log1p(sf), (sf - 2.5) / 2.5], dim=-1)
        u = (
            self.proj_l5(self.norm_l5(h_l5.float()))
            + self.proj_l17(self.norm_l17(h_l17.float()))
            + self.proj_l23(self.norm_l23(h_l23.float()))
            + self.proj_surp(s_feat)
        )
        m = tok_mask.unsqueeze(-1).float()
        u = u * m
        u = u + F.gelu(self.conv1(u.transpose(1, 2))).transpose(1, 2) * m
        u = u + F.gelu(self.conv2(u.transpose(1, 2))).transpose(1, 2) * m
        return self.norm_out(u) * m


class SpanMergeV7bCompressor(nn.Module):
    """DOC-355 SpanMerge-AM v7b Compressor: Disjoint Spans + Surprisal Pins + Fail-Loud Closure Anchors."""

    def __init__(self, cfg: SpanMergeV7bConfig):
        super().__init__()
        self.cfg = cfg
        S, H, D, C, R = cfg.num_slots, cfg.nkv, cfg.hd, cfg.d_ctx, cfg.r_res
        self.ctx_enc = LocalContextEncoder(cfg.hidden_size, C)

        # Zero-init per-slot per-head token saliency scorers -> exact uniform mean at step 0
        self.score_k = nn.Linear(C, S * H)
        self.score_v = nn.Linear(C, S * H)
        nn.init.zeros_(self.score_k.weight)
        nn.init.zeros_(self.score_k.bias)
        nn.init.zeros_(self.score_v.weight)
        nn.init.zeros_(self.score_v.bias)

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

        # Token saliency scores [B, S, H, L]
        sk_all = self.score_k(u).view(B, L_tot, S, H).permute(0, 2, 3, 1)
        sv_all = self.score_v(u).view(B, L_tot, S, H).permute(0, 2, 3, 1)

        # Shared closure & gist anchor slots across all 8 slots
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

        # Cache span+pin masks by unique (m_body, m_pins) pair
        mask_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

        k_mem_slots: list[torch.Tensor] = []
        v_mem_slots: list[torch.Tensor] = []
        valid_slots: list[torch.Tensor] = []
        b_pref_list: list[torch.Tensor] = []
        b_dec_list: list[torch.Tensor] = []
        log_r_list: list[torch.Tensor] = []
        closure_counts: list[int] = []

        for fi in range(S):
            m_b = self.cfg.m_body_per_slot[fi]
            m_p = self.cfg.m_pins_per_slot[fi]
            m_content = m_b + m_p
            key = (m_b, m_p)
            if key not in mask_cache:
                sm_b, vb_b, lr_b = build_pinned_span_mask_and_counts(
                    body_lens, surp, L_tot, m_b, m_p, self.cfg.overlap_pad, device
                )
                sf = sm_b.float()
                u_sp = torch.einsum("bml,blc->bmc", sf / sf.sum(dim=-1, keepdim=True).clamp(min=1.0), u)
                mask_cache[key] = (sm_b, vb_b, lr_b, u_sp)
            span_mask, valid_body, log_r, u_span = mask_cache[key]

            # Per-slot saliency-weighted span merge (exact 1.0 weight on every 1-hot verbatim pin!)
            sm = span_mask[:, None, :, :]  # [B, 1, M_content, L]
            sk = sk_all[:, fi].unsqueeze(2)  # [B, H, 1, L]
            sv = sv_all[:, fi].unsqueeze(2)
            wk = F.softmax(torch.where(sm, sk, neg_inf), dim=-1) * sm.float()
            wv = F.softmax(torch.where(sm, sv, neg_inf), dim=-1) * sm.float()
            wk = wk / wk.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            wv = wv / wv.sum(dim=-1, keepdim=True).clamp(min=1e-9)

            k_body = torch.einsum("bhml,blhd->bmhd", wk, kf[:, fi])  # [B, M_content, H, D]
            v_body = torch.einsum("bhml,blhd->bmhd", wv, vf[:, fi])

            # LIVE factorized low-rank residual adapter for slot fi
            rk = self.res_k_down(u_span).view(B, m_content, S, self.cfg.r_res)[:, :, fi, :]
            dk = torch.einsum("bmr,rd->bmd", rk, self.res_k_up[fi]).view(B, m_content, H, D)
            rv = self.res_v_down(u_span).view(B, m_content, S, self.cfg.r_res)[:, :, fi, :]
            dv = torch.einsum("bmr,rd->bmd", rv, self.res_v_up[fi]).view(B, m_content, H, D)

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

            assert k_ex.shape[1] == self.cfg.m_closure, (
                f"Closure mismatch on slot {fi}: got {k_ex.shape[1]}, expected {self.cfg.m_closure}"
            )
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
            "k_mem_slots": k_mem_slots,               # list[8] of [B, M_fi, NKV, HD]
            "v_mem_slots": v_mem_slots,               # list[8] of [B, M_fi, NKV, HD]
            "mem_valid_slots": valid_slots,           # list[8] of [B, M_fi] bool
            "b_pref": torch.stack(b_pref_list, dim=1),# [B, 8]
            "b_dec": torch.stack(b_dec_list, dim=1),  # [B, 8]
            "log_r": torch.stack(log_r_list, dim=1),  # [B, 8]
            "closure_counts": closure_counts,         # list[8] of int
            "closure_count": min(closure_counts),     # scalar min across slots
        }


def concat_mounted_chunks_v7(
    chunk_outs: Sequence[dict[str, Any]],
    plen: int,
    total_q_len: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Concatenate K >= 1 compiled chunks into per-slot tensors WITH EXACT PER-CHUNK BIASES!"""
    S = len(chunk_outs[0]["k_mem_slots"])
    k_slots, v_slots, mv_slots, b_tok_slots = [], [], [], []
    for fi in range(S):
        ks = [c["k_mem_slots"][fi] for c in chunk_outs]
        vs = [c["v_mem_slots"][fi] for c in chunk_outs]
        mvs = [c["mem_valid_slots"][fi] for c in chunk_outs]
        k_cat = torch.cat(ks, dim=1)
        v_cat = torch.cat(vs, dim=1)
        mv_cat = torch.cat(mvs, dim=1)
        b_chunks = []
        for c, k_c in zip(chunk_outs, ks):
            m_c = k_c.shape[1]
            bp = c["b_pref"][:, fi][:, None, None].expand(-1, plen, m_c)
            bd = c["b_dec"][:, fi][:, None, None].expand(-1, total_q_len - plen, m_c)
            b_chunks.append(torch.cat([bp, bd], dim=1))
        b_cat = torch.cat(b_chunks, dim=2)
        k_slots.append(k_cat)
        v_slots.append(v_cat)
        mv_slots.append(mv_cat)
        b_tok_slots.append(b_cat)
    return k_slots, v_slots, mv_slots, b_tok_slots


def topk_kl_loss_tail_preserving(
    student_logits: torch.Tensor,     # [N, V] float32
    teacher_top_ids: torch.Tensor,    # [N, K] long
    teacher_top_logp: torch.Tensor,   # [N, K] float32 (EXACT unrenormalized full-vocab log_softmax!)
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact (K+1)-bucket tail-preserving forward KL divergence KL(p_teacher || p_student)."""
    if student_logits.numel() == 0:
        return student_logits.new_zeros(())
    if temperature != 1.0:
        raise ValueError("Use temperature=1.0 for exact cached full-vocab tail-preserving KL")
    t_lp = teacher_top_logp.float()
    t_p_k = t_lp.exp().clamp(0.0, 1.0)
    t_p_sum = t_p_k.sum(dim=-1)
    t_p_tail = (1.0 - t_p_sum).clamp(min=1e-7)

    s_logp_full = F.log_softmax(student_logits.float(), dim=-1)
    s_lp_k = s_logp_full.gather(-1, teacher_top_ids)
    s_p_tail = (1.0 - s_lp_k.exp().sum(dim=-1)).clamp(min=1e-7)

    kl_top = (t_p_k * (t_lp - s_lp_k)).sum(dim=-1)
    kl_tail = t_p_tail * (t_p_tail.log() - s_p_tail.log())
    return (kl_top + kl_tail).clamp(min=0.0).mean()


def resolve_inkling_text_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError("Cannot locate Inkling text model with `.layers`")


def get_lm_head_and_softcap(model: nn.Module):
    lm_head = getattr(model, "lm_head", None)
    softcap_mod = getattr(model, "logit_softcap", None)
    if softcap_mod is not None:
        return lm_head, softcap_mod
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    softcap = getattr(text_cfg, "final_logit_softcapping", None) if text_cfg is not None else None
    return lm_head, softcap


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    b, nkv, slen, hd = hidden_states.shape
    return hidden_states[:, :, None, :, :].expand(b, nkv, n_rep, slen, hd).reshape(b, nkv * n_rep, slen, hd)


@torch.no_grad()
def extract_all8_chunk_features(
    model: nn.Module,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    tm = resolve_inkling_text_model(model)
    cfg = tm.config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    l5_idx = loop_start - 1
    l11_idx = loop_start + (loop_end - loop_start) // 2 - 1
    l17_idx = loop_end - 1
    l23_idx = len(tm.layers) - 1

    kv_buf: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {l5_idx: [], l11_idx: [], l17_idx: [], l23_idx: []}
    tmp_k: dict[int, torch.Tensor] = {}
    hooks = []

    def _mk_k(lid: int):
        def _h(_m, _i, out):
            tmp_k[lid] = out.transpose(1, 2).detach()
        return _h

    def _mk_v(lid: int):
        def _h(_m, _i, out):
            kv_buf[lid].append((tmp_k[lid], out.transpose(1, 2).detach()))
        return _h

    for lid in (l5_idx, l11_idx, l17_idx, l23_idx):
        hooks.append(tm.layers[lid].self_attn.k_proj.register_forward_hook(_mk_k(lid)))
        hooks.append(tm.layers[lid].self_attn.v_proj.register_forward_hook(_mk_v(lid)))

    h_buf: dict[str, list[torch.Tensor]] = {"l5": [], "l17": [], "l23": []}

    def _mk_hl(tag: str):
        def _h(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            h_buf[tag].append(t.detach())
        return _h

    hooks.append(tm.layers[l5_idx].register_forward_hook(_mk_hl("l5")))
    hooks.append(tm.layers[l17_idx].register_forward_hook(_mk_hl("l17")))
    hooks.append(tm.layers[l23_idx].register_forward_hook(_mk_hl("l23")))

    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = out.logits.float()
        logp = F.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = input_ids[:, 1:].unsqueeze(-1)
        nll = -logp.gather(-1, tgt).squeeze(-1)
        surp = torch.cat([torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32), nll], dim=1).unsqueeze(-1)
        ordered = [
            kv_buf[l5_idx][0], kv_buf[l11_idx][0], kv_buf[l17_idx][0], kv_buf[l23_idx][0],
            kv_buf[l11_idx][1], kv_buf[l17_idx][1], kv_buf[l11_idx][2], kv_buf[l17_idx][2],
        ]
        return {
            "k_nat": torch.stack([kv[0] for kv in ordered], dim=1),
            "v_nat": torch.stack([kv[1] for kv in ordered], dim=1),
            "h_l5": h_buf["l5"][0],
            "h_l17_p2": h_buf["l17"][-1],
            "h_l23_coda": h_buf["l23"][0],
            "surp": surp,
        }
    finally:
        for hk in hooks:
            hk.remove()


def _attn_forward_with_explicit_mem_v7(
    mod: nn.Module,
    hidden_states: torch.Tensor,
    key_hidden_states: torch.Tensor,
    value_hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
    relative_distance: torch.Tensor,
    *,
    conv_mask: torch.Tensor | None = None,
    cache: Any = None,
    cache_offset: int = 0,
    position_ids: torch.Tensor,
    k_mem_fi: torch.Tensor | None = None,
    v_mem_fi: torch.Tensor | None = None,
    mem_valid_fi: torch.Tensor | None = None,
    b_mem_tok_fi: torch.Tensor | None = None,
):
    cache_layer_idx = mod.layer_idx + cache_offset
    input_shape = hidden_states.shape[:-1]
    q_len = hidden_states.shape[1]

    query_states = mod.q_proj(hidden_states, position_ids)
    key_states = mod.k_proj(key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, position_ids=position_ids)
    value_states = mod.v_proj(value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, position_ids=position_ids)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, cache_layer_idx, kwargs={"position_ids": position_ids})

    position_bias = mod.relative_position_bias(hidden_states, relative_distance, position_ids)
    sinks = mod.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

    k_live = _repeat_kv(key_states, mod.num_key_value_groups)
    v_live = _repeat_kv(value_states, mod.num_key_value_groups)
    live_logits = torch.matmul(query_states, k_live.transpose(2, 3)) * mod.scaling
    if position_bias is not None:
        live_logits = live_logits + position_bias
    if attention_mask is not None:
        live_logits = live_logits + attention_mask

    if k_mem_fi is None or v_mem_fi is None or mem_valid_fi is None:
        all_logits = torch.cat([live_logits.float(), sinks.float()], dim=-1)
        probs = F.softmax(all_logits, dim=-1)[..., :-1].to(query_states.dtype)
        attn_out = torch.matmul(probs, v_live)
    else:
        km = _repeat_kv(k_mem_fi.transpose(1, 2).to(query_states.dtype), mod.num_key_value_groups)
        vm = _repeat_kv(v_mem_fi.transpose(1, 2).to(query_states.dtype), mod.num_key_value_groups)
        mem_logits = torch.matmul(query_states, km.transpose(2, 3)) * mod.scaling
        if b_mem_tok_fi is not None:
            bm = b_mem_tok_fi[:, -q_len:, :] if b_mem_tok_fi.shape[1] >= q_len else b_mem_tok_fi[:, :1, :]
            mem_logits = mem_logits + bm[:, None, :, :].to(mem_logits.dtype)
        neg_inf = torch.tensor(torch.finfo(torch.float32).min, device=mem_logits.device, dtype=torch.float32)
        mem_logits_f = torch.where(mem_valid_fi[:, None, None, :], mem_logits.float(), neg_inf)
        m_tot = km.shape[2]
        all_logits = torch.cat([mem_logits_f, live_logits.float(), sinks.float()], dim=-1)
        probs = F.softmax(all_logits, dim=-1).to(query_states.dtype)
        attn_out = torch.matmul(probs[..., :m_tot], vm) + torch.matmul(probs[..., m_tot:-1], v_live)

    attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
    attn_out = mod.o_proj(attn_out, hidden_states)
    return attn_out, None


def forward_inkling_with_membank_v7(
    model: nn.Module,
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
    *,
    k_mem_slots: Sequence[torch.Tensor] | None = None,
    v_mem_slots: Sequence[torch.Tensor] | None = None,
    mem_valid_slots: Sequence[torch.Tensor] | None = None,
    b_mem_tok_slots: Sequence[torch.Tensor] | None = None,
    grad_checkpoint: bool = True,
) -> torch.Tensor:
    """Stateless, gradient-checkpoint-safe 42-layer Inkling forward with variable per-slot & per-chunk KV."""
    tm = resolve_inkling_text_model(model)
    cfg = tm.config
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    l5_idx = loop_start - 1
    l11_idx = loop_start + (loop_end - loop_start) // 2 - 1
    l17_idx = loop_end - 1
    l23_idx = len(tm.layers) - 1

    inputs_embeds = tm.embed_tokens(input_ids)
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
    mask_kwargs = {
        "config": cfg,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    causal_mask_mapping = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    rel_dist_mapping = {
        "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
        "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
    }

    def _call_layer_with_fi(layer, h, bs, msgs, fi: int | None, km_fi, vm_fi, mv_fi, bm_fi):
        am = causal_mask_mapping[layer.attention_type]
        rd = rel_dist_mapping[layer.attention_type]
        cm = causal_mask_mapping["linear_attention"]
        if fi is None or km_fi is None:
            if msgs is None:
                return layer(h, bs, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, position_ids=position_ids)
            return layer(h, bs, msgs, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, cache_offset=0, position_ids=position_ids)
        sa = layer.self_attn
        orig = sa.forward

        def _stateless_fwd(hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None, cache_offset=0, **kw):
            return _attn_forward_with_explicit_mem_v7(
                sa, hidden_states, key_hidden_states, value_hidden_states, attention_mask, relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset,
                position_ids=kw["position_ids"],
                k_mem_fi=km_fi, v_mem_fi=vm_fi, mem_valid_fi=mv_fi, b_mem_tok_fi=bm_fi,
            )

        sa.forward = _stateless_fwd
        try:
            if msgs is None:
                return layer(h, bs, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, position_ids=position_ids)
            return layer(h, bs, msgs, attention_mask=am, relative_distance=rd, conv_mask=cm, cache=None, cache_offset=0, position_ids=position_ids)
        finally:
            sa.forward = orig

    def _run_layer(layer, h, bs, msgs, fi: int | None):
        km_fi = None if (k_mem_slots is None or fi is None) else k_mem_slots[fi]
        vm_fi = None if (v_mem_slots is None or fi is None) else v_mem_slots[fi]
        mv_fi = None if (mem_valid_slots is None or fi is None) else mem_valid_slots[fi]
        bm_fi = None if (b_mem_tok_slots is None or fi is None) else b_mem_tok_slots[fi]
        use_ckpt = grad_checkpoint and torch.is_grad_enabled() and (
            h.requires_grad or bs.requires_grad or (km_fi is not None and km_fi.requires_grad)
        )
        if use_ckpt:
            def _fn(h_, bs_, msgs_, km_, vm_, bm_):
                return _call_layer_with_fi(layer, h_, bs_, msgs_, fi, km_, vm_, mv_fi, bm_)
            return checkpoint(_fn, h, bs, msgs, km_fi, vm_fi, bm_fi, use_reentrant=False)
        return _call_layer_with_fi(layer, h, bs, msgs, fi, km_fi, vm_fi, mv_fi, bm_fi)

    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    for lid in range(loop_start):
        layer = tm.layers[lid]
        fi = 0 if lid == l5_idx else None
        new_h = _run_layer(layer, hidden_states, block_states, None, fi)
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    pre_loop_h, pre_loop_bs = hidden_states, block_states
    num_pre = pre_loop_bs.shape[-2]

    for lid in range(loop_start, loop_end):
        layer = tm.layers[lid]
        fi = 1 if lid == l11_idx else (2 if lid == l17_idx else None)
        new_h = _run_layer(layer, hidden_states, block_states, None, fi)
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    pass_fi = {1: (4, 5), 2: (6, 7)}
    for loop_idx in range(1, int(cfg.loop_num_passes)):
        prev_bs = block_states[..., num_pre + 1 :, :]
        prev_h = hidden_states
        hidden_states, block_states = pre_loop_h, pre_loop_bs
        fi11, fi17 = pass_fi[loop_idx]
        for local_i, lid in enumerate(range(loop_start, loop_end)):
            layer = tm.layers[lid]
            msgs = tm.message_input(prev_bs, prev_h, local_i)
            fi = fi11 if lid == l11_idx else (fi17 if lid == l17_idx else None)
            new_h = _run_layer(layer, hidden_states, block_states, msgs, fi)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_h

    for lid in range(loop_end, len(tm.layers)):
        layer = tm.layers[lid]
        fi = 3 if lid == l23_idx else None
        new_h = _run_layer(layer, hidden_states, block_states, None, fi)
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        hidden_states = new_h

    hidden_states = tm.final_input(block_states, hidden_states)[0]
    hidden_states = tm.norm(hidden_states).to(inputs_embeds.dtype)
    lm_head, softcap = get_lm_head_and_softcap(model)
    logits = lm_head(hidden_states).float()
    if softcap is not None:
        logits = float(softcap) * torch.tanh(logits / float(softcap)) if isinstance(softcap, (int, float)) else softcap(logits)
    return logits
