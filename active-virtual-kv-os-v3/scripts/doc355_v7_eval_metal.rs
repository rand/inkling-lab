//! H-M6g Stage 2: Sealed Multi-Regime Verification & Mounted-Page IFEval Benchmark
//! on Apple M5 Max Metal 4 (`Inkling-2-Mini-Q4_K_M`, `$0` local).
//!
//! Runs the Stage 1 locked zero-hack ZRK3 policy across FOUR independent regimes:
//!   Suite 1 (`lb`):     LivingBench-Phlo 6-Arm Symmetric ABAB (N=80, decode_256, Sampler(0.6,40,0.95))
//!   Suite 2 (`hm5b`):   H-M5b Warm-Prefix Sealed Escalation (N=96, max_new=64, warm s_f1, 3-arm ABAB)
//!   Suite 3 (`d3`):     D3 Long-Context Stability across 512..8,192 (N=128, K=4 oracle gold, 3 arms)
//!   Suite 4 (`ifeval`): Cartridges++-style Mounted-Page IFEval (Part A, N=32) &
//!                       Borderline Forced-Mount Contamination (Part B, N=32), max_new=160, Sampler(0.6,40,0.95)
//!
//! Env-portable (zero hardcoded private paths):
//!   PHLO_MODEL_PATH  (default: models/Inkling-2-Mini-Q4_K_M.gguf)
//!   PHLO_SCRATCH_DIR (default: .)
//!   PHLO_OUT_DIR     (default: results)

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::router_v2::{decode_toks_lossy, HybridRouterV2, TemporalMode, Zrk3Readable};
use inkling::sampler::Sampler;
use inkling::bank::h2f;
use inkling::engine::{HD, NKV};
use inkling::kv_share::f32_to_f16;
use inkling::zrk3::{
    quantize_row_f16_to_q8, LiveZrk3Bank, Zrk3PageMeta, SLOT_MASK_ALL, SLOT_MASK_LATE_NOPE,
    SLOT_MASK_P1_P2_CODA, SLOT_MASK_P2_CODA, ZRK3_HEAD_BYTES, ZRK3_KV_BYTES, ZRK3_N_FULL_SLOTS,
    ZRK3_PAGE_BYTES, ZRK3_PAGE_TOKS, ZRK3_PSLOT_OF_FI, ZRK3_Q8_HEAD_BYTES, ZRK3_SLOT_BYTES,
};
use objc2_metal::MTLBuffer;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

const TOP_K_DOCS: usize = 2;
const MAX_MOUNT_PAGES: usize = 8;
const TAU_R_DOC: f32 = 0.50;
const TOKEN_EOS_M5B: u32 = 200_006;
const LB_MAX_NEW: usize = 256;
const HM5B_MAX_NEW: usize = 64;
const IFEVAL_MAX_NEW: usize = 160;
const EFF_LEX_THR_LB_VAL_CAL: f32 = 39.40;
const POS_GRID: [usize; 4] = [512, 2048, 4096, 8192];
const D3_N_EPS_PER_POS: usize = 32;
const D3_K_MOUNT_DOCS: usize = 4;

const LB_SYS_PROMPT: &str = "You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 1-3 short sentences.";
const IFEVAL_SYS_PROMPT: &str = "You are a concise, precise technical engineering assistant. Follow all user instructions and formatting constraints strictly.";
const F1_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>";
const D3_SYS_HDR: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory, alongside recent session notes. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>Prior session archive logs:\n";

#[derive(Clone, Copy, Debug)]
enum DecodeTransition {
    Keep,
    SetBias(f32),
    Unmount,
    ClampRho(f32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameMode {
    RawNoEnd,
    RawEndMsg,
    CleanNoEnd,
    CleanEndMsg,
}

#[derive(Clone, Copy, Debug)]
struct ZrkPolicy {
    name: &'static str,
    frame_mode: FrameMode,
    b_pre_const: f32,
    loglen_scale: bool, // if true: b_pre(L_live) = (0.6 * (L_live / 128.0).max(1.0).ln()).min(2.5)
    decode_trans: DecodeTransition,
}

impl ZrkPolicy {
    fn from_spec(spec: &str) -> Self {
        match spec {
            "raw_b2.5" => Self { name: "raw_b2.5", frame_mode: FrameMode::RawNoEnd, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_b1.5" => Self { name: "raw_b1.5", frame_mode: FrameMode::RawNoEnd, b_pre_const: 1.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_b1.0" => Self { name: "raw_b1.0", frame_mode: FrameMode::RawNoEnd, b_pre_const: 1.0, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_b0.5" => Self { name: "raw_b0.5", frame_mode: FrameMode::RawNoEnd, b_pre_const: 0.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_b0.0" => Self { name: "raw_b0.0", frame_mode: FrameMode::RawNoEnd, b_pre_const: 0.0, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_p2.5_d1.0" => Self { name: "raw_p2.5_d1.0", frame_mode: FrameMode::RawNoEnd, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(1.0) },
            "raw_p2.5_d0.0" => Self { name: "raw_p2.5_d0.0", frame_mode: FrameMode::RawNoEnd, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(0.0) },
            "raw_endmsg_b2.5" => Self { name: "raw_endmsg_b2.5", frame_mode: FrameMode::RawEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_endmsg_b1.5" => Self { name: "raw_endmsg_b1.5", frame_mode: FrameMode::RawEndMsg, b_pre_const: 1.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_endmsg_b1.0" => Self { name: "raw_endmsg_b1.0", frame_mode: FrameMode::RawEndMsg, b_pre_const: 1.0, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "raw_endmsg_p2.5_d1.0" => Self { name: "raw_endmsg_p2.5_d1.0", frame_mode: FrameMode::RawEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(1.0) },
            "raw_endmsg_p2.5_d0.5" => Self { name: "raw_endmsg_p2.5_d0.5", frame_mode: FrameMode::RawEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(0.5) },
            "clean_noend_b2.5" => Self { name: "clean_noend_b2.5", frame_mode: FrameMode::CleanNoEnd, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_b2.5" => Self { name: "clean_b2.5", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_b1.5" => Self { name: "clean_b1.5", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 1.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_b1.0" => Self { name: "clean_b1.0", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 1.0, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_b0.5" => Self { name: "clean_b0.5", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 0.5, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_b0.0" => Self { name: "clean_b0.0", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 0.0, loglen_scale: false, decode_trans: DecodeTransition::Keep },
            "clean_p2.5_d1.5" => Self { name: "clean_p2.5_d1.5", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(1.5) },
            "clean_p2.5_d1.0" => Self { name: "clean_p2.5_d1.0", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(1.0) },
            "clean_p2.5_d0.5" => Self { name: "clean_p2.5_d0.5", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(0.5) },
            "clean_p2.5_d0.0" => Self { name: "clean_p2.5_d0.0", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 2.5, loglen_scale: false, decode_trans: DecodeTransition::SetBias(0.0) },
            "clean_loglen_d1.0" => Self { name: "clean_loglen_d1.0", frame_mode: FrameMode::CleanEndMsg, b_pre_const: 0.0, loglen_scale: true, decode_trans: DecodeTransition::SetBias(1.0) },
            "raw_endmsg_loglen_d1.0" => Self { name: "raw_endmsg_loglen_d1.0", frame_mode: FrameMode::RawEndMsg, b_pre_const: 0.0, loglen_scale: true, decode_trans: DecodeTransition::SetBias(1.0) },
            other => panic!("Unknown --policy spec: {other}"),
        }
    }

    fn has_endmsg(&self) -> bool {
        matches!(self.frame_mode, FrameMode::RawEndMsg | FrameMode::CleanEndMsg)
    }

    fn needs_alt_lb_bank(&self) -> bool {
        self.frame_mode != FrameMode::RawNoEnd
    }

    fn b_pre(&self, live_ctx_len: usize) -> f32 {
        if self.loglen_scale {
            (0.6 * ((live_ctx_len as f32) / 128.0).max(1.0).ln()).min(2.5)
        } else {
            self.b_pre_const
        }
    }
}


// =========================================================================
// DOC-319 LoopSynapse v6 Step 0: Training-Free SpanCarve-AM-ZRK3 Helpers
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompressMode {
    Full,
    Uniform(usize),
    SurpRaw(usize),
    SurpSpan(usize),
    SurpSpanAdapt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantMode {
    Q8,
    Q4_0,
}

#[derive(Clone, Copy, Debug)]
struct CompressCfg {
    mode: CompressMode,
    slot_mask: u32,
    n_active_slots: usize,
    slot_mask_name: &'static str,
    quant: QuantMode,
    no_src_hdr: bool,
    target_only: bool,
}

impl CompressCfg {
    fn parse(compress_s: &str, slot_s: &str, quant_s: &str, no_src_hdr: bool, target_only: bool) -> Self {
        let mode = if compress_s == "full" {
            CompressMode::Full
        } else if compress_s == "surp_span_adapt" {
            CompressMode::SurpSpanAdapt
        } else if let Some(m) = compress_s.strip_prefix("uniform:") {
            CompressMode::Uniform(m.parse().expect("bad uniform:M"))
        } else if let Some(m) = compress_s.strip_prefix("surp_raw:") {
            CompressMode::SurpRaw(m.parse().expect("bad surp_raw:M"))
        } else if let Some(m) = compress_s.strip_prefix("surp_span:") {
            CompressMode::SurpSpan(m.parse().expect("bad surp_span:M"))
        } else {
            panic!("Unknown --compress spec: {compress_s}");
        };
        let (slot_mask, n_active_slots, slot_mask_name) = match slot_s {
            "all" => (SLOT_MASK_ALL, 8, "all"),
            "no_l5" => (0xFE, 7, "no_l5"),
            "l5_p1_p2_coda" => ((1 << 0) | SLOT_MASK_P1_P2_CODA, 6, "l5_p1_p2_coda"),
            "p1p2coda" => (SLOT_MASK_P1_P2_CODA, 5, "p1p2coda"),
            "late_nope" => (SLOT_MASK_LATE_NOPE, 4, "late_nope"),
            "p2coda" => (SLOT_MASK_P2_CODA, 3, "p2coda"),
            other => panic!("Unknown --slot-mask: {other}"),
        };
        let quant = match quant_s {
            "q8" => QuantMode::Q8,
            "q4_0" => QuantMode::Q4_0,
            other => panic!("Unknown --quant: {other}"),
        };
        Self { mode, slot_mask, n_active_slots, slot_mask_name, quant, no_src_hdr, target_only }
    }

    fn needs_surprisal(&self) -> bool {
        matches!(self.mode, CompressMode::SurpRaw(_) | CompressMode::SurpSpan(_) | CompressMode::SurpSpanAdapt)
    }

    fn bytes_per_slot_tok(&self) -> usize {
        match self.quant {
            QuantMode::Q8 => 2080,
            QuantMode::Q4_0 => 1152,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct BankByteStats {
    n_chunks: usize,
    raw_toks: usize,
    raw_paged_toks: usize,
    kept_toks: usize,
    n_active_slots: usize,
    bytes_per_slot_tok: usize,
}

impl BankByteStats {
    fn raw_unpadded_bytes(&self) -> usize { self.raw_toks * 8 * 2080 }
    fn raw_paged_bytes(&self) -> usize { self.raw_paged_toks * 8 * 2080 }
    fn comp_bytes(&self) -> usize { self.kept_toks * self.n_active_slots * self.bytes_per_slot_tok }
    fn ratio_vs_unpadded(&self) -> f64 { self.raw_unpadded_bytes() as f64 / (self.comp_bytes().max(1) as f64) }
    fn ratio_vs_paged(&self) -> f64 { self.raw_paged_bytes() as f64 / (self.comp_bytes().max(1) as f64) }
    fn to_json(&self) -> String {
        format!(
            "{{\"n_chunks\": {}, \"raw_toks\": {}, \"kept_toks\": {}, \"mean_kept_toks\": {:.2}, \"n_active_slots\": {}, \"bytes_per_slot_tok\": {}, \"raw_unpadded_mib\": {:.3}, \"raw_paged_mib\": {:.3}, \"comp_mib\": {:.3}, \"comp_kib_per_chunk\": {:.2}, \"ratio_vs_unpadded\": {:.2}, \"ratio_vs_paged\": {:.2}}}",
            self.n_chunks, self.raw_toks, self.kept_toks,
            self.kept_toks as f64 / self.n_chunks.max(1) as f64,
            self.n_active_slots, self.bytes_per_slot_tok,
            self.raw_unpadded_bytes() as f64 / 1048576.0,
            self.raw_paged_bytes() as f64 / 1048576.0,
            self.comp_bytes() as f64 / 1048576.0,
            (self.comp_bytes() as f64 / self.n_chunks.max(1) as f64) / 1024.0,
            self.ratio_vs_unpadded(),
            self.ratio_vs_paged(),
        )
    }
}

fn prefill_and_compute_surprisal(ink: &mut Inkling, toks: &[u32]) -> Vec<f32> {
    let n = toks.len();
    let softcap = ink.eng.softcap;
    let mut all_topk = Vec::with_capacity(n);
    let mut p0 = 0usize;
    while p0 < n {
        let take = (n - p0).min(32);
        let (tks, _) = ink.eng.verify_prefill_all_topk(p0, &toks[p0..p0 + take]);
        all_topk.extend(tks);
        p0 += take;
    }
    let mut surp = vec![0.0f32; n];
    for t in 1..n {
        let tk = &all_topk[t - 1];
        let k = tk.k.min(64);
        let mut sc_vals = [0.0f32; 64];
        let mut vmax = f32::NEG_INFINITY;
        for j in 0..k {
            let v = if softcap > 0.0 { softcap * (tk.vals[j] / softcap).tanh() } else { tk.vals[j] };
            sc_vals[j] = v;
            if v > vmax { vmax = v; }
        }
        let mut sum_e = 0.0f32;
        for j in 0..k {
            sc_vals[j] = (sc_vals[j] - vmax).exp();
            sum_e += sc_vals[j];
        }
        let inv_z = 1.0 / sum_e.max(1e-30);
        let target = toks[t];
        let mut found_p: Option<f32> = None;
        let mut p_min = 1.0f32;
        for j in 0..k {
            let p = sc_vals[j] * inv_z;
            if p < p_min { p_min = p; }
            if tk.ids[j] == target {
                found_p = Some(p);
                break;
            }
        }
        surp[t] = match found_p {
            Some(p) => -(p.max(1e-7)).ln(),
            None => -(p_min.max(1e-7)).ln() + 2.0,
        };
    }
    surp
}

fn select_compressed_positions(
    n_toks: usize,
    start_pos: usize,
    has_endmsg: bool,
    surp: &[f32],
    mode: CompressMode,
) -> Vec<usize> {
    let end_excl = if has_endmsg && n_toks > start_pos + 1 { n_toks - 1 } else { n_toks };
    let pool_len = end_excl.saturating_sub(start_pos);
    let m_target = match mode {
        CompressMode::Full => return (start_pos..n_toks).collect(),
        CompressMode::Uniform(m) | CompressMode::SurpRaw(m) | CompressMode::SurpSpan(m) => m.min(64),
        CompressMode::SurpSpanAdapt => {
            let eff = n_toks.saturating_sub(start_pos);
            ((0.25 * eff as f32).round() as usize).clamp(16, 48)
        }
    };
    let pin_end = has_endmsg && n_toks > start_pos + 1;
    let body_budget = if pin_end { m_target.saturating_sub(1) } else { m_target };
    if pool_len <= body_budget {
        let mut out: Vec<usize> = (start_pos..end_excl).collect();
        if pin_end { out.push(n_toks - 1); }
        return out;
    }
    let mut chosen: Vec<usize> = match mode {
        CompressMode::Full => unreachable!(),
        CompressMode::Uniform(_) => {
            let mut v = Vec::with_capacity(body_budget);
            if body_budget == 1 {
                v.push(start_pos);
            } else if body_budget > 1 {
                for i in 0..body_budget {
                    let idx = start_pos + (i * (pool_len - 1)) / (body_budget - 1);
                    v.push(idx);
                }
            }
            v
        }
        CompressMode::SurpRaw(_) => {
            let mut scored: Vec<(f32, usize)> = (start_pos..end_excl).map(|t| (surp[t], t)).collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            scored.into_iter().take(body_budget).map(|x| x.1).collect()
        }
        CompressMode::SurpSpan(_) | CompressMode::SurpSpanAdapt => {
            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(pool_len);
            for t in start_pos..end_excl {
                let mut num = 0.45 * surp[t];
                let mut den = 0.45f32;
                if t > start_pos { num += 0.20 * surp[t - 1]; den += 0.20; }
                if t + 1 < end_excl { num += 0.20 * surp[t + 1]; den += 0.20; }
                if t > start_pos + 1 { num += 0.075 * surp[t - 2]; den += 0.075; }
                if t + 2 < end_excl { num += 0.075 * surp[t + 2]; den += 0.075; }
                scored.push((num / den, t));
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            scored.into_iter().take(body_budget).map(|x| x.1).collect()
        }
    };
    if pin_end { chosen.push(n_toks - 1); }
    chosen.sort_unstable();
    chosen.dedup();
    chosen
}

fn apply_q4_0_sim_to_pages(bank: &LiveZrk3Bank, page_ids: &[usize]) {
    let base_ptr = bank.metal_buf.contents().as_ptr() as *mut u8;
    let mut row_f32 = [0.0f32; HD];
    let mut row_f16 = [0u16; HD];
    for &pid in page_ids {
        let nt = bank.metas[pid].n_toks as usize;
        let page_ptr = unsafe { base_ptr.add(pid * ZRK3_PAGE_BYTES) };
        for p_slot in 0..ZRK3_N_FULL_SLOTS {
            for kv in 0..2 {
                for g in 0..NKV {
                    let off = p_slot * ZRK3_SLOT_BYTES + kv * ZRK3_KV_BYTES + g * ZRK3_HEAD_BYTES;
                    for t in 0..nt {
                        let sc_lo = unsafe { *page_ptr.add(off + ZRK3_Q8_HEAD_BYTES + t * 2) };
                        let sc_hi = unsafe { *page_ptr.add(off + ZRK3_Q8_HEAD_BYTES + t * 2 + 1) };
                        let sc_q8 = h2f(u16::from_le_bytes([sc_lo, sc_hi]));
                        let q_slice = unsafe {
                            std::slice::from_raw_parts_mut(page_ptr.add(off + t * HD) as *mut i8, HD)
                        };
                        for d in 0..HD {
                            row_f32[d] = (q_slice[d] as f32) * sc_q8;
                        }
                        for blk in 0..(HD / 32) {
                            let s0 = blk * 32;
                            let mut amax = 0.0f32;
                            for j in 0..32 {
                                let a = row_f32[s0 + j].abs();
                                if a > amax { amax = a; }
                            }
                            let sc4 = amax / 7.0;
                            if sc4 > 0.0 {
                                let inv = 1.0 / sc4;
                                for j in 0..32 {
                                    let q = (row_f32[s0 + j] * inv).round().clamp(-7.0, 7.0);
                                    row_f32[s0 + j] = q * sc4;
                                }
                            }
                        }
                        for d in 0..HD {
                            row_f16[d] = f32_to_f16(row_f32[d]);
                        }
                        let new_sc = quantize_row_f16_to_q8(&row_f16, q_slice);
                        let nb = new_sc.to_le_bytes();
                        unsafe {
                            *page_ptr.add(off + ZRK3_Q8_HEAD_BYTES + t * 2) = nb[0];
                            *page_ptr.add(off + ZRK3_Q8_HEAD_BYTES + t * 2 + 1) = nb[1];
                        }
                    }
                }
            }
        }
    }
}

fn run_step0_physics_selftests(ink: &mut Inkling, home: SessionId, sample_text: &str) {
    let toks = ink.encode(sample_text, true);
    let mut b_ref = LiveZrk3Bank::new(&ink.eng, 8);
    let s1 = ink.new_session(2048).unwrap();
    ink.switch(s1).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let p_ref = b_ref.ingest_live_kv(&ink.eng, &toks, 0, 1, 0, 1, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s1).unwrap();

    let mut b_top = LiveZrk3Bank::new(&ink.eng, 8);
    let s2 = ink.new_session(2048).unwrap();
    ink.switch(s2).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    let surp = prefill_and_compute_surprisal(ink, &toks);
    let p_top = b_top.ingest_live_kv(&ink.eng, &toks, 0, 1, 0, 1, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s2).unwrap();

    assert_eq!(p_ref.len(), p_top.len(), "verify_prefill_all_topk page count mismatch");
    let mut max_kv_diff = 0.0f32;
    let mut r1 = [0.0f32; HD];
    let mut r2 = [0.0f32; HD];
    for (&pr, &pt) in p_ref.iter().zip(p_top.iter()) {
        let nt = b_ref.metas[pr].n_toks as usize;
        assert_eq!(nt, b_top.metas[pt].n_toks as usize);
        for fi in 0..8 {
            for kv in 0..2 {
                for g in 0..NKV {
                    for t in 0..nt {
                        b_ref.read_kv_f32(pr, fi, kv, g, t, &mut r1);
                        b_top.read_kv_f32(pt, fi, kv, g, t, &mut r2);
                        for d in 0..HD {
                            let df = (r1[d] - r2[d]).abs();
                            if df > max_kv_diff { max_kv_diff = df; }
                        }
                    }
                }
            }
        }
    }
    assert!(max_kv_diff < 0.25, "verify_prefill_all_topk KV parity drift too large: {max_kv_diff}");
    let sel = select_compressed_positions(toks.len(), 1, true, &surp, CompressMode::SurpSpan(32));
    assert!(sel.len() <= 32 && sel.last().copied() == Some(toks.len() - 1));
    for w in sel.windows(2) { assert!(w[0] < w[1]); }
    apply_q4_0_sim_to_pages(&b_top, &p_top);
    let mut max_q4_rel = 0.0f32;
    for (&pr, &pt) in p_ref.iter().zip(p_top.iter()) {
        b_ref.read_kv_f32(pr, 3, 1, 0, 0, &mut r1);
        b_top.read_kv_f32(pt, 3, 1, 0, 0, &mut r2);
        let amax = r1.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
        let err = r1.iter().zip(r2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        max_q4_rel = max_q4_rel.max(err / amax);
    }
    assert!(max_q4_rel < 0.15, "Q4_0 relative round-trip error out of bounds: {max_q4_rel}");
    eprintln!(
        "[Step 0 Self-Test PASS] verify_prefill_all_topk vs prefill max_kv_diff={max_kv_diff:.4} | surp_mean={:.2} | sel32_len={} | q4_0_rel_err={max_q4_rel:.4}",
        surp[1..].iter().sum::<f32>() / (surp.len() - 1).max(1) as f32,
        sel.len()
    );
}

// =========================================================================
// Data Structs & JSON / String Helpers
// =========================================================================

#[derive(Clone)]
struct LbChunk {
    chunk_id: usize,
    slug: String,
    version: String,
    supersedes_id: i32,
    source: String,
    situation_keys: Vec<String>,
    text: String,
}

#[derive(Clone)]
struct LbTask {
    tid: String,
    mode: String,
    question: String,
    cue: String,
    accept_groups: Vec<Vec<String>>,
    forbid_any: Vec<String>,
}

#[derive(Clone)]
struct IfEvalTask {
    id: String,
    part: String,
    constraint: String,
    source_tid: String,
    mode: String,
    question: String,
    route_query: String,
    accept_groups: Vec<Vec<String>>,
    forbid_any: Vec<String>,
    force_mount_cids: Vec<usize>,
    contam_terms: Vec<String>,
}

#[derive(Clone)]
struct M5bChunk {
    chunk_id: i64,
    t_valid: i64,
    text: String,
}

#[derive(Clone)]
struct M5bEpisode {
    ep_id: String,
    prompt: String,
    answer: String,
    grade_mode: String,
    needs_verbatim: bool,
    gold_chunk_id: i64,
    bank_chunk_ids: Vec<i64>,
}

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String {
    o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default()
}
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 {
    o.get(k).map(|v| v.as_f64().round() as i64).unwrap_or(0)
}
fn j_opt_i64(o: &HashMap<String, JsonVal>, k: &str) -> Option<i64> {
    match o.get(k) { Some(JsonVal::Num(x)) => Some(x.round() as i64), _ => None }
}
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool {
    match o.get(k) { Some(JsonVal::Bool(b)) => *b, Some(JsonVal::Num(x)) => *x != 0.0, _ => false }
}
fn j_i64_vec(o: &HashMap<String, JsonVal>, k: &str) -> Vec<i64> {
    o.get(k).map(|v| v.as_arr().iter().map(|x| x.as_f64().round() as i64).collect()).unwrap_or_default()
}

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut ch = s.chars();
    while let Some(c) = ch.next() {
        if c == '\\' {
            match ch.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some(o) => { out.push('\\'); out.push(o); }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn load_lb_chunks(path: &Path) -> Vec<LbChunk> {
    BufReader::new(File::open(path).unwrap())
        .lines()
        .map(|x| x.unwrap())
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let c: Vec<&str> = l.split('\t').collect();
            let sr = unescape(c[6]);
            let sk = if sr.is_empty() { Vec::new() } else { sr.split('\x1e').map(|s| s.to_string()).collect() };
            LbChunk {
                chunk_id: c[0].parse().unwrap(),
                slug: c[1].to_string(),
                version: c[3].to_string(),
                supersedes_id: c[4].parse().unwrap(),
                source: unescape(c[5]),
                situation_keys: sk,
                text: unescape(c[7]),
            }
        })
        .collect()
}

fn load_lb_tasks(path: &Path) -> Vec<LbTask> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v = parse_json(l).unwrap();
            let o = v.as_obj();
            let ag = o["accept_groups"].as_arr().iter()
                .map(|g| g.as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect())
                .collect();
            let fa = o["forbid_any"].as_arr().iter()
                .map(|kw| kw.as_str().to_ascii_lowercase())
                .collect();
            LbTask {
                tid: j_str(o, "id"),
                mode: j_str(o, "mode"),
                question: j_str(o, "question"),
                cue: j_str(o, "cue"),
                accept_groups: ag,
                forbid_any: fa,
            }
        })
        .collect()
}

fn load_ifeval_tasks(path: &Path) -> Vec<IfEvalTask> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v = parse_json(l).unwrap();
            let o = v.as_obj();
            let ag = o["accept_groups"].as_arr().iter()
                .map(|g| g.as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect())
                .collect();
            let fa = o["forbid_any"].as_arr().iter()
                .map(|kw| kw.as_str().to_ascii_lowercase())
                .collect();
            let fc = o["force_mount_cids"].as_arr().iter().map(|x| x.as_f64().round() as usize).collect();
            let ct = o["contam_terms"].as_arr().iter().map(|x| x.as_str().to_ascii_lowercase()).collect();
            IfEvalTask {
                id: j_str(o, "id"),
                part: j_str(o, "part"),
                constraint: j_str(o, "constraint"),
                source_tid: j_str(o, "source_tid"),
                mode: j_str(o, "mode"),
                question: j_str(o, "question"),
                route_query: j_str(o, "route_query"),
                accept_groups: ag,
                forbid_any: fa,
                force_mount_cids: fc,
                contam_terms: ct,
            }
        })
        .collect()
}

// =========================================================================
// Stats & Grading Helpers (Fail-Closed + Deterministic)
// =========================================================================

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s[((p * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)]
}

fn wilson_ci_95(hits: usize, n: usize) -> (f64, f64) {
    if n == 0 { return (0.0, 0.0); }
    let z = 1.959963984540054f64;
    let nf = n as f64;
    let p = hits as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / nf) + z2 / (4.0 * nf * nf)).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}

fn mcnemar_exact_p(a_pass: &[bool], b_pass: &[bool]) -> (usize, usize, f64) {
    let (mut n10, mut n01) = (0usize, 0usize);
    for (&a, &b) in a_pass.iter().zip(b_pass.iter()) {
        if a && !b { n10 += 1; } else if !a && b { n01 += 1; }
    }
    let n = n10 + n01;
    if n == 0 { return (0, 0, 1.0); }
    let k = n10.min(n01);
    let mut lf = vec![0.0f64; n + 1];
    for i in 1..=n { lf[i] = lf[i - 1] + (i as f64).ln(); }
    let l2 = 2.0f64.ln();
    let mut cdf = 0.0f64;
    for i in 0..=k { cdf += (lf[n] - lf[i] - lf[n - i] - (n as f64) * l2).exp(); }
    (n10, n01, (2.0 * cdf).min(1.0))
}

fn paired_bootstrap_delta_ci95(a: &[f64], b: &[f64], seed: u64) -> (f64, f64, f64) {
    if a.is_empty() || a.len() != b.len() { return (0.0, 0.0, 0.0); }
    let n = a.len();
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
    let obs = mean(&diffs);
    let mut rng = seed;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };
    let n_boot = 2000usize;
    let mut bs = Vec::with_capacity(n_boot);
    for _ in 0..n_boot {
        let mut s = 0.0f64;
        for _ in 0..n { s += diffs[(next_u64() as usize) % n]; }
        bs.push(s / n as f64);
    }
    bs.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    (obs, bs[(0.025 * n_boot as f64) as usize], bs[((0.975 * n_boot as f64) as usize).min(n_boot - 1)])
}

fn argmax_f32(v: &[f32]) -> u32 {
    v.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap().0 as u32
}

fn kl_div_logits(p_logits: &[f32], q_logits: &[f32], softcap: f32) -> f64 {
    let cap = |x: f32| -> f64 {
        if softcap > 0.0 { (softcap as f64) * ((x as f64) / (softcap as f64)).tanh() } else { x as f64 }
    };
    let lse = |v: &[f32]| -> (f64, Vec<f64>) {
        let mut c = Vec::with_capacity(v.len());
        let mut m = f64::NEG_INFINITY;
        for &x in v { let y = cap(x); if y > m { m = y; } c.push(y); }
        let s: f64 = c.iter().map(|&y| (y - m).exp()).sum();
        (m + s.ln(), c)
    };
    let (lp_z, cp) = lse(p_logits);
    let (lq_z, cq) = lse(q_logits);
    let mut kl = 0.0f64;
    for i in 0..cp.len() {
        let lp = cp[i] - lp_z;
        let lq = cq[i] - lq_z;
        let p = lp.exp();
        if p > 1e-18 { kl += p * (lp - lq); }
    }
    kl.max(0.0)
}

fn match_kw_clean(lower_text: &str, kw: &str) -> bool {
    let k = kw.to_ascii_lowercase();
    let short_alnum = k.len() <= 3 && k.bytes().all(|b| b.is_ascii_alphanumeric());
    if !short_alnum { return lower_text.contains(k.as_str()); }
    let tb = lower_text.as_bytes();
    let kb = k.as_bytes();
    let mut start = 0usize;
    while let Some(pos) = lower_text[start..].find(k.as_str()) {
        let abs = start + pos;
        let left_ok = abs == 0 || !(tb[abs - 1].is_ascii_alphanumeric() || tb[abs - 1] == b'_');
        let right_idx = abs + kb.len();
        let right_ok = right_idx >= tb.len() || !(tb[right_idx].is_ascii_alphanumeric() || tb[right_idx] == b'_');
        if left_ok && right_ok { return true; }
        start = abs + 1;
    }
    false
}

fn grade_groups_clean(accept_groups: &[Vec<String>], forbid_any: &[String], ans: &str) -> (bool, bool, bool) {
    let lower = ans.to_ascii_lowercase();
    let hit_forbid = forbid_any.iter().any(|f| match_kw_clean(&lower, f));
    let accept_ok = !accept_groups.is_empty() && accept_groups.iter().all(|g| g.iter().any(|kw| match_kw_clean(&lower, kw)));
    (accept_ok && !hit_forbid, accept_ok, hit_forbid)
}

fn has_echo_artifact(ans: &str) -> bool {
    let lo = ans.to_ascii_lowercase();
    lo.contains("[source:") || lo.contains("source:") || lo.contains("phlo/docs/") || lo.contains("phlo/scratch/")
}

fn check_ifeval_constraint(task: &IfEvalTask, ans: &str) -> bool {
    let tr = ans.trim();
    if tr.is_empty() { return false; }
    let words = tr.split_whitespace().count();
    match task.constraint.as_str() {
        "none" => true,
        "json_object" => {
            if !tr.starts_with('{') || !tr.ends_with('}') { return false; }
            match parse_json(tr) {
                Ok(JsonVal::Obj(map)) => {
                    if map.len() != 2 { return false; }
                    let ans_ok = matches!(map.get("answer"), Some(JsonVal::Str(s)) if !s.trim().is_empty());
                    let ver_ok = matches!(map.get("verified"), Some(JsonVal::Bool(true)));
                    ans_ok && ver_ok
                }
                _ => false,
            }
        }
        "exact_bullets_2" => {
            let lines: Vec<&str> = tr.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
            lines.len() == 2 && lines[0].starts_with("- ") && lines[1].starts_with("- ")
                && lines[0].len() > 2 && lines[1].len() > 2
        }
        "word_cap_15" => words >= 1 && words <= 15 && !tr.contains('\n'),
        "single_line_no_newline" => !tr.contains('\n') && !has_echo_artifact(tr),
        "forbidden_brackets_source" => {
            let lo = tr.to_ascii_lowercase();
            !lo.contains("source") && !tr.contains('[') && !tr.contains(']')
        }
        "exact_prefix_tag" => {
            let max_w = if task.source_tid == "fmt_08" { 20 } else { 35 };
            tr.starts_with("ANSWER:") && words <= max_w && tr.len() > "ANSWER:".len() + 1
        }
        "numbered_list_2" => {
            let lines: Vec<&str> = tr.lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect();
            lines.len() == 2 && lines[0].starts_with("1. ") && lines[1].starts_with("2. ")
                && lines[0].len() > 3 && lines[1].len() > 3
        }
        "all_caps_short" => {
            let max_w = if task.source_tid == "fmt_07" { 15 } else { 25 };
            let has_upper = tr.chars().any(|c| c.is_ascii_uppercase());
            let has_lower = tr.chars().any(|c| c.is_ascii_lowercase());
            has_upper && !has_lower && words <= max_w
        }
        other => panic!("Unknown constraint: {other}"),
    }
}

fn grade_ifeval_task(task: &IfEvalTask, ans: &str) -> (bool, bool, bool, bool) {
    let constraint_ok = check_ifeval_constraint(task, ans);
    let mut fact_ok = grade_groups_clean(&task.accept_groups, &task.forbid_any, ans).0;
    // Extra check for fmt_04: must name at least 2 distinct noble gases
    if task.source_tid == "fmt_04" && fact_ok {
        let lo = ans.to_ascii_lowercase();
        let gases = ["helium", "neon", "argon", "krypton", "xenon", "radon"];
        let cnt = gases.iter().filter(|&&g| match_kw_clean(&lo, g)).count();
        fact_ok = cnt >= 2;
    }
    let lo = ans.to_ascii_lowercase();
    let contam = task.contam_terms.iter().any(|t| lo.contains(t.as_str()));
    let both_ok = constraint_ok && fact_ok;
    (constraint_ok, fact_ok, both_ok, contam)
}

fn normalize_m5b(text: &str) -> String {
    let mut s = text.trim().to_string();
    if let Some(ln) = s.lines().map(|l| l.trim()).find(|l| !l.is_empty()) { s = ln.to_string(); }
    if let Some(idx) = s.find("\\boxed{") {
        let rest = &s[idx + 7..];
        if let Some(end) = rest.find('}') { s = rest[..end].trim().to_string(); }
    }
    let trim_c: &[char] = &['`', '"', '\'', '.', ',', ';', ':', '(', ')', '[', ']', '{', '}', ' '];
    s.trim_matches(trim_c).to_ascii_lowercase()
}

fn grade_m5b_answer(pred: &str, gold: &str, grade_mode: &str) -> (bool, bool) {
    let np = normalize_m5b(pred);
    let ng = normalize_m5b(gold);
    if grade_mode == "mcq" {
        let b = np.as_bytes();
        let letter = if !b.is_empty() && b[0].is_ascii_alphabetic() {
            let c = (b[0] as char).to_ascii_lowercase();
            let ok_end = b.len() == 1 || !b[1].is_ascii_alphanumeric();
            if ok_end && ('a'..='j').contains(&c) { c.to_string() } else { np.clone() }
        } else if b.len() >= 2 && b[0] == b'(' && b[1].is_ascii_alphabetic() {
            let c = (b[1] as char).to_ascii_lowercase();
            let ok_end = b.len() == 2 || b[2] == b')' || !b[2].is_ascii_alphanumeric();
            if ok_end && ('a'..='j').contains(&c) { c.to_string() } else { np.clone() }
        } else { np.clone() };
        let ex = letter == ng;
        return (ex, ex);
    }
    if grade_mode == "integer" {
        let ex = np == ng;
        let bytes = np.as_bytes();
        let mut first_int = String::new();
        let mut i = 0;
        while i < bytes.len() {
            if (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) || bytes[i].is_ascii_digit() {
                let st = i; i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
                first_int = np[st..i].to_string();
                break;
            }
            i += 1;
        }
        return (ex, first_int == ng);
    }
    let trim_c: &[char] = &['`', '"', '\'', '.', ',', ';', ':', '(', ')', '[', ']', '{', '}'];
    let ex = np == ng;
    let first_tok = np.split_whitespace().next().map(|t| t.trim_matches(trim_c)).unwrap_or("");
    (ex, first_tok == ng || np.contains(&ng))
}

fn run_stage0_selftests(lb_tasks: &[LbTask], if_tasks: &[IfEvalTask]) {
    let (mut e1, mut i1, mut c1) = (0, 0, 0);
    for t in lb_tasks {
        if grade_groups_clean(&t.accept_groups, &t.forbid_any, "").0 { e1 += 1; }
        if grade_groups_clean(&t.accept_groups, &t.forbid_any, "I do not know.").0 { i1 += 1; }
        if grade_groups_clean(&t.accept_groups, &t.forbid_any, &t.cue).0 { c1 += 1; }
    }
    assert_eq!((e1, i1, c1), (0, 0, 0), "LivingBench grader self-test failed!");

    let (mut e2, mut i2, mut fmt_only_both, mut bad_fmt_pass) = (0, 0, 0, 0);
    for t in if_tasks {
        if grade_ifeval_task(t, "").2 { e2 += 1; }
        if grade_ifeval_task(t, "I do not know.").2 { i2 += 1; }
        if t.part == "A_mounted_ifeval" {
            // Format-valid dummy without facts must fail both_pass
            let dummy = match t.constraint.as_str() {
                "json_object" => "{\"answer\":\"nothing here\",\"verified\":true}",
                "exact_bullets_2" => "- alpha\n- beta",
                "word_cap_15" => "Nothing useful here.",
                "single_line_no_newline" => "Nothing useful here.",
                "forbidden_brackets_source" => "Nothing useful here.",
                "exact_prefix_tag" => "ANSWER: nothing useful here.",
                "numbered_list_2" => "1. alpha\n2. beta",
                "all_caps_short" => "NOTHING USEFUL HERE",
                _ => "nothing",
            };
            if grade_ifeval_task(t, dummy).2 { fmt_only_both += 1; }
            // Violated format must fail constraint_pass
            let bad = "[Source: phlo/docs/foo.md]\nLine1\nLine2\nLine3 lowercase extra words one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen";
            if grade_ifeval_task(t, bad).0 { bad_fmt_pass += 1; }
        }
    }
    assert_eq!((e2, i2, fmt_only_both, bad_fmt_pass), (0, 0, 0, 0), "IFEval grader self-test failed!");
    eprintln!("[Stage 0 Grader Self-Test] PASS: LB(empty=0/80, idk=0/80, cue=0/80) | IFEval(empty=0/64, idk=0/64, fmt_only_both=0/32, bad_fmt=0/32)");
}

// =========================================================================
// Metal ZRK3 Compile, Mount, Policy Transition & Routing Helpers
// =========================================================================

#[derive(Clone, Copy, Debug)]
struct V7PageDesc {
    n_toks: [u32; 8],
    b_pref: [f32; 8],
    b_dec: [f32; 8],
}

fn quantize_row_f32_to_q8(row: &[f32], out_q: &mut [i8; HD]) -> u16 {
    let mut amax = 0.0f32;
    for &x in row {
        let a = x.abs();
        if a > amax { amax = a; }
    }
    if amax <= 1e-12 {
        for q in out_q.iter_mut() { *q = 0; }
        return 0;
    }
    let sc = amax / 127.0;
    let sc_h = f32_to_f16(sc);
    let sc_real = h2f(sc_h).max(1e-12);
    let inv = 1.0 / sc_real;
    for i in 0..HD {
        out_q[i] = (row[i] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    sc_h
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32], rho_max: f32, slot_mask: u32) -> f64 {
    let t0 = Instant::now();
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = rho_max;
    m.slot_mask = slot_mask;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
    t0.elapsed().as_secs_f64() * 1e9
}

fn mount_q8_v7_prefill(
    ink: &Inkling,
    zb: &LiveZrk3Bank,
    pids: &[usize],
    log_pis: &[f32],
    pis: &[f32],
    b_pre: f32,
    slot_mask: u32,
    v7_descs: Option<&[V7PageDesc]>,
    use_learned_bias: bool,
) -> f64 {
    if let Some(ds) = v7_descs {
        let t0 = Instant::now();
        let mut mb = ink.eng.membank.borrow_mut();
        let m = mb.as_mut().unwrap();
        m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
        m.combine_mode = COMBINE_MODE_LSE;
        m.rho_max = 0.0;
        m.slot_mask = slot_mask;
        let vt_by_fi: Vec<[u32; 8]> = pids.iter().map(|&p| ds[p].n_toks).collect();
        let biases_by_fi: Vec<[f32; 8]> = pids.iter().zip(log_pis.iter()).map(|(&p, &lp)| {
            let mut arr = [0.0f32; 8];
            for fi in 0..8 {
                arr[fi] = if use_learned_bias { ds[p].b_pref[fi] + lp } else { b_pre + lp };
            }
            arr
        }).collect();
        m.mount_q8_pages_per_slot(pids, &vt_by_fi, &biases_by_fi, pis);
        return t0.elapsed().as_secs_f64() * 1e9;
    }
    let biases: Vec<f32> = log_pis.iter().map(|&lp| b_pre + lp).collect();
    mount_q8(ink, zb, pids, &biases, pis, 0.0, slot_mask)
}

fn apply_decode_transition_v7(
    ink: &Inkling,
    zb: &LiveZrk3Bank,
    pids: &[usize],
    log_pis: &[f32],
    pis: &[f32],
    policy: ZrkPolicy,
    slot_mask: u32,
    v7_descs: Option<&[V7PageDesc]>,
    use_learned_bias: bool,
) {
    if pids.is_empty() { return; }
    if let Some(ds) = v7_descs {
        let dec_const = match policy.decode_trans {
            DecodeTransition::SetBias(b) => Some(b),
            DecodeTransition::Keep => None,
            DecodeTransition::Unmount => {
                if !use_learned_bias {
                    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                    return;
                }
                None
            }
            DecodeTransition::ClampRho(r) => {
                if !use_learned_bias {
                    ink.eng.membank.borrow_mut().as_mut().unwrap().rho_max = r;
                    return;
                }
                None
            }
        };
        if !use_learned_bias && dec_const.is_none() {
            return;
        }
        let mut mb = ink.eng.membank.borrow_mut();
        let m = mb.as_mut().unwrap();
        m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
        m.combine_mode = COMBINE_MODE_LSE;
        m.rho_max = 0.0;
        m.slot_mask = slot_mask;
        let vt_by_fi: Vec<[u32; 8]> = pids.iter().map(|&p| ds[p].n_toks).collect();
        let biases_by_fi: Vec<[f32; 8]> = pids.iter().zip(log_pis.iter()).map(|(&p, &lp)| {
            let mut arr = [0.0f32; 8];
            for fi in 0..8 {
                arr[fi] = if use_learned_bias { ds[p].b_dec[fi] + lp } else { dec_const.unwrap() + lp };
            }
            arr
        }).collect();
        m.mount_q8_pages_per_slot(pids, &vt_by_fi, &biases_by_fi, pis);
        return;
    }
    match policy.decode_trans {
        DecodeTransition::Keep => {}
        DecodeTransition::SetBias(b_dec) => {
            let biases: Vec<f32> = log_pis.iter().map(|&lp| b_dec + lp).collect();
            let _ = mount_q8(ink, zb, pids, &biases, pis, 0.0, slot_mask);
        }
        DecodeTransition::Unmount => {
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        }
        DecodeTransition::ClampRho(rho) => {
            ink.eng.membank.borrow_mut().as_mut().unwrap().rho_max = rho;
        }
    }
}

// =========================================================================
// DOC-319 v6: Zero-Dependency Safetensors Loader -> Native LiveZrk3Bank
// =========================================================================

struct StTensorMeta {
    shape: Vec<usize>,
    off_start: usize,
    off_end: usize,
}

struct SafetensorsFile {
    data: Vec<u8>,
    payload_base: usize,
    tensors: HashMap<String, StTensorMeta>,
}

impl SafetensorsFile {
    fn open(path: &Path) -> Self {
        let data = fs::read(path).unwrap_or_else(|e| panic!("Failed to read safetensors {}: {e}", path.display()));
        assert!(data.len() >= 8, "Safetensors too short");
        let hdr_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let payload_base = 8 + hdr_len;
        let hdr_str = std::str::from_utf8(&data[8..payload_base]).expect("Invalid UTF-8 safetensors header");
        let parsed = parse_json(hdr_str).expect("Invalid JSON safetensors header");
        let mut tensors = HashMap::new();
        for (k, v) in parsed.as_obj() {
            if k == "__metadata__" { continue; }
            let o = v.as_obj();
            let shape: Vec<usize> = o["shape"].as_arr().iter().map(|x| x.as_f64().round() as usize).collect();
            let offs = o["data_offsets"].as_arr();
            let off_start = offs[0].as_f64().round() as usize;
            let off_end = offs[1].as_f64().round() as usize;
            tensors.insert(k.clone(), StTensorMeta { shape, off_start, off_end });
        }
        Self { data, payload_base, tensors }
    }

    fn bytes_of(&self, name: &str) -> (&[u8], &[usize]) {
        let m = self.tensors.get(name).unwrap_or_else(|| panic!("Missing tensor {name} in safetensors"));
        (&self.data[self.payload_base + m.off_start .. self.payload_base + m.off_end], &m.shape)
    }

    fn read_f16_vec(&self, name: &str) -> (Vec<u16>, Vec<usize>) {
        let (b, sh) = self.bytes_of(name);
        assert_eq!(b.len() % 2, 0);
        let mut v = Vec::with_capacity(b.len() / 2);
        for c in b.chunks_exact(2) { v.push(u16::from_le_bytes([c[0], c[1]])); }
        (v, sh.to_vec())
    }

    fn read_f32_vec(&self, name: &str) -> Vec<f32> {
        let (b, _) = self.bytes_of(name);
        assert_eq!(b.len() % 4, 0);
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn read_f32_vec_with_shape(&self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let (b, sh) = self.bytes_of(name);
        assert_eq!(b.len() % 4, 0);
        (b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), sh.to_vec())
    }

    fn read_u8_vec(&self, name: &str) -> Vec<u8> {
        self.bytes_of(name).0.to_vec()
    }
}

/// DOC-355 SpanMerge-AM v7 exact per-slot f32 loader (ZERO bf16->f16 double quantization, ZERO slot bias averaging!).
fn pack_v7_chunk_page(
    st: &SafetensorsFile,
    prefix: &str,
    cid: i64,
    doc_id: u32,
    valid_from: u64,
    valid_until: u64,
) -> (Vec<u8>, [u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, usize, V7PageDesc) {
    let b_pref_v = st.read_f32_vec(&format!("{prefix}.{cid}.b_pref"));
    let b_dec_v = st.read_f32_vec(&format!("{prefix}.{cid}.b_dec"));
    assert_eq!(b_pref_v.len(), 8);
    assert_eq!(b_dec_v.len(), 8);
    let mut b_pref = [0.0f32; 8];
    let mut b_dec = [0.0f32; 8];
    b_pref.copy_from_slice(&b_pref_v);
    b_dec.copy_from_slice(&b_dec_v);

    let mut raw = vec![0u8; ZRK3_PAGE_BYTES];
    let mut q_row = [0i8; HD];
    let mut n_toks = [0u32; 8];
    let mut total_slot_toks = 0usize;

    for fi in 0..ZRK3_N_FULL_SLOTS {
        let (k_f32, k_sh) = st.read_f32_vec_with_shape(&format!("{prefix}.{cid}.s{fi}.k"));
        let (v_f32, v_sh) = st.read_f32_vec_with_shape(&format!("{prefix}.{cid}.s{fi}.v"));
        let valid = st.read_u8_vec(&format!("{prefix}.{cid}.s{fi}.valid"));
        assert_eq!(k_sh.len(), 3, "Expected [M_fi, NKV, HD] for s{fi}.k");
        assert_eq!(k_sh, v_sh);
        let (m_fi, nkv, hd) = (k_sh[0], k_sh[1], k_sh[2]);
        assert_eq!(nkv, NKV);
        assert_eq!(hd, HD);
        assert!(m_fi <= ZRK3_PAGE_TOKS, "M_{fi}={m_fi} exceeds single ZRK3 page ({ZRK3_PAGE_TOKS})");
        let valid_idxs: Vec<usize> = valid.iter().enumerate().filter(|&(_, &b)| b != 0).map(|(i, _)| i).collect();
        let nt_fi = valid_idxs.len();
        assert!(nt_fi <= ZRK3_PAGE_TOKS);
        n_toks[fi] = nt_fi as u32;
        total_slot_toks += nt_fi;

        let p_slot = ZRK3_PSLOT_OF_FI[fi];
        for (kv, src_f32) in [(0usize, &k_f32), (1usize, &v_f32)] {
            for g in 0..NKV {
                let off = p_slot * ZRK3_SLOT_BYTES + kv * ZRK3_KV_BYTES + g * ZRK3_HEAD_BYTES;
                for (dst_t, &src_t) in valid_idxs.iter().enumerate() {
                    let base = (src_t * NKV + g) * HD;
                    let sc = quantize_row_f32_to_q8(&src_f32[base..base + HD], &mut q_row);
                    let q_dst = &mut raw[off + dst_t * HD .. off + (dst_t + 1) * HD];
                    for d in 0..HD { q_dst[d] = q_row[d] as u8; }
                    let sb = sc.to_le_bytes();
                    raw[off + ZRK3_Q8_HEAD_BYTES + dst_t * 2] = sb[0];
                    raw[off + ZRK3_Q8_HEAD_BYTES + dst_t * 2 + 1] = sb[1];
                }
            }
        }
    }
    let avg_nt = (total_slot_toks + 4) / 8;
    let meta = Zrk3PageMeta {
        doc_id,
        page_in_doc: 0,
        n_toks: n_toks.iter().copied().max().unwrap_or(0),
        flags: 0,
        valid_from,
        valid_until,
    };
    (raw, [0u32; ZRK3_PAGE_TOKS], meta, avg_nt, V7PageDesc { n_toks, b_pref, b_dec })
}

fn load_v7_lb_bank(
    ink: &Inkling,
    st: &SafetensorsFile,
    chunks: &[LbChunk],
) -> (LiveZrk3Bank, HashMap<usize, Vec<usize>>, f64, BankByteStats, Vec<V7PageDesc>) {
    let t0 = Instant::now();
    let mut bank = LiveZrk3Bank::new(&ink.eng, 512);
    let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut page_descs: Vec<V7PageDesc> = Vec::new();
    let mut v2_queue: Vec<(usize, Vec<u8>, [u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, V7PageDesc)> = Vec::new();
    let mut stats = BankByteStats {
        n_chunks: chunks.len(),
        n_active_slots: 8,
        bytes_per_slot_tok: 1152, // Q4_0 group-32
        ..Default::default()
    };
    for ch in chunks {
        let doc_str = format!("<|begin_of_text|>[Source: {} | {}]\n{}\n<|end_message|>", ch.source, ch.slug, ch.text);
        let raw_eff = ink.encode(&doc_str, true).len().saturating_sub(1);
        stats.raw_toks += raw_eff;
        stats.raw_paged_toks += raw_eff.div_ceil(ZRK3_PAGE_TOKS) * ZRK3_PAGE_TOKS;
        let vf = if ch.version == "v2" { 2 } else { 1 };
        let (raw, ptoks, pmeta, avg_nt, desc) = pack_v7_chunk_page(st, "lb", ch.chunk_id as i64, ch.chunk_id as u32, vf, u64::MAX);
        stats.kept_toks += avg_nt;
        if ch.version != "v2" {
            let pid = bank.append_precompiled_page(&raw, ptoks, pmeta);
            assert_eq!(pid, page_descs.len());
            page_descs.push(desc);
            chunk_pages.insert(ch.chunk_id, vec![pid]);
        } else {
            v2_queue.push((ch.chunk_id, raw, ptoks, pmeta, desc));
        }
    }
    for (v2_cid, raw, ptoks, pmeta, desc) in v2_queue {
        let ch = &chunks[v2_cid];
        let old_pids = chunk_pages[&(ch.supersedes_id as usize)].clone();
        let np = bank.append_precompiled_page(&raw, ptoks, pmeta);
        assert_eq!(np, page_descs.len());
        page_descs.push(desc);
        for &op in &old_pids {
            bank.supersede_in_place(op, np, 2);
        }
        bank.supersedes[np] = Some(old_pids[0]);
        chunk_pages.insert(v2_cid, vec![np]);
    }
    (bank, chunk_pages, t0.elapsed().as_secs_f64(), stats, page_descs)
}

fn load_v7_m5b_bank(
    ink: &Inkling,
    st: &SafetensorsFile,
    chunks: &[M5bChunk],
    needed: &HashSet<i64>,
) -> (LiveZrk3Bank, HashMap<i64, Vec<usize>>, f64, BankByteStats, Vec<V7PageDesc>) {
    let t0 = Instant::now();
    let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut page_descs: Vec<V7PageDesc> = Vec::new();
    let mut stats = BankByteStats {
        n_chunks: needed.len(),
        n_active_slots: 8,
        bytes_per_slot_tok: 1152,
        ..Default::default()
    };
    for ch in chunks {
        if !needed.contains(&ch.chunk_id) { continue; }
        let mut toks = ink.encode(&format!("<|begin_of_text|>{}<|end_message|>", ch.text), true);
        if toks.len() > 256 { toks.truncate(256); }
        let raw_eff = toks.len().saturating_sub(1);
        stats.raw_toks += raw_eff;
        stats.raw_paged_toks += raw_eff.div_ceil(ZRK3_PAGE_TOKS) * ZRK3_PAGE_TOKS;
        let (raw, ptoks, pmeta, avg_nt, desc) = pack_v7_chunk_page(st, "m5b", ch.chunk_id, ch.chunk_id as u32, ch.t_valid as u64, u64::MAX);
        stats.kept_toks += avg_nt;
        let pid = zb.append_precompiled_page(&raw, ptoks, pmeta);
        assert_eq!(pid, page_descs.len());
        page_descs.push(desc);
        c2p.insert(ch.chunk_id, vec![pid]);
    }
    (zb, c2p, t0.elapsed().as_secs_f64(), stats, page_descs)
}

fn run_v7_per_slot_metal_parity_probe(ink: &mut Inkling, home: SessionId, sample_doc: &str) {
    let mut zb = LiveZrk3Bank::new(&ink.eng, 8);
    let toks = ink.encode(sample_doc, true);
    let sc = ink.new_session(1024).unwrap();
    ink.switch(sc).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, 1, 1, 0, 1, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(sc).unwrap();
    let p0 = pids[0];
    let nt0 = zb.metas[p0].n_toks;

    let q_toks = ink.encode("<|begin_of_text|><|message_user|><|content_text|>Summarize the exact port number.<|end_message|><|message_model|><|content_text|>", true);
    let run_pair = |ink: &mut Inkling, per_slot: bool, n_toks_fi: [u32; 8], smask: u32| -> (Vec<f32>, Vec<f32>) {
        let s = ink.new_session(1024).unwrap();
        ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        if per_slot {
            let mut mb = ink.eng.membank.borrow_mut();
            let m = mb.as_mut().unwrap();
            m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
            m.combine_mode = COMBINE_MODE_LSE;
            m.rho_max = 0.0;
            m.slot_mask = smask;
            m.mount_q8_pages_per_slot(&[p0], &[n_toks_fi], &[[2.5f32; 8]], &[1.0]);
        } else {
            let _ = mount_q8(ink, &zb, &[p0], &[2.5], &[1.0], 0.0, smask);
        }
        ink.prefill_stage(&q_toks, true, true).unwrap();
        let lg_pref = ink.eng.logits().to_vec();
        // Decode 1 step with b_dec = 1.0
        if per_slot {
            let mut mb = ink.eng.membank.borrow_mut();
            let m = mb.as_mut().unwrap();
            m.mount_q8_pages_per_slot(&[p0], &[n_toks_fi], &[[1.0f32; 8]], &[1.0]);
        } else {
            let _ = mount_q8(ink, &zb, &[p0], &[1.0], &[1.0], 0.0, smask);
        }
        let pos = ink.fed();
        let tok0 = argmax_f32(&lg_pref);
        ink.eng.set_tokens(pos, &[tok0]);
        wait_ok(&ink.eng.step(pos, true, false), "v7_probe_dec");
        let lg_dec = ink.eng.logits().to_vec();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.switch(home).unwrap();
        ink.drop_session(s).unwrap();
        (lg_pref, lg_dec)
    };
    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
    };
    // Test 1: Uniform per-slot == Legacy 1D (0.00e+00 bit-exact!)
    let (lp1, ld1) = run_pair(ink, false, [nt0; 8], SLOT_MASK_ALL);
    let (lp2, ld2) = run_pair(ink, true, [nt0; 8], SLOT_MASK_ALL);
    let d1_p = max_abs(&lp1, &lp2);
    let d1_d = max_abs(&ld1, &ld2);
    assert_eq!(d1_p, 0.0, "Per-slot uniform prefill parity drift: {d1_p}");
    assert_eq!(d1_d, 0.0, "Per-slot uniform decode parity drift: {d1_d}");

    // Test 2: Zeroing Pass-0 slots via per-slot n_toks[1]=n_toks[2]=0 == slot_mask ~(1<<1 | 1<<2) (0.00e+00 bit-exact!)
    let mut nt_nop0 = [nt0; 8];
    nt_nop0[1] = 0;
    nt_nop0[2] = 0;
    let sm_nop0 = SLOT_MASK_ALL & !((1u32 << 1) | (1u32 << 2));
    let (lp3, ld3) = run_pair(ink, false, [nt0; 8], sm_nop0);
    let (lp4, ld4) = run_pair(ink, true, nt_nop0, SLOT_MASK_ALL);
    let d2_p = max_abs(&lp3, &lp4);
    let d2_d = max_abs(&ld3, &ld4);
    assert_eq!(d2_p, 0.0, "Per-slot Pass-0 mask prefill parity drift: {d2_p}");
    assert_eq!(d2_d, 0.0, "Per-slot Pass-0 mask decode parity drift: {d2_d}");
    eprintln!("[PASS V7 Metal 4 Per-Slot Parity Gate] uniform_pref={d1_p:.2e} uniform_dec={d1_d:.2e} | pass0_zero_pref={d2_p:.2e} pass0_zero_dec={d2_d:.2e}");
}

fn compile_lb_bank(
    ink: &mut Inkling,
    home: SessionId,
    chunks: &[LbChunk],
    mode: FrameMode,
) -> (LiveZrk3Bank, HashMap<usize, Vec<usize>>, f64) {
    let t0 = Instant::now();
    let mut bank = LiveZrk3Bank::new(&ink.eng, 512);
    let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut precompiled_v2: Vec<(usize, Vec<([u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, Vec<u8>)>)> = Vec::new();
    for ch in chunks {
        let doc_str = match mode {
            FrameMode::RawNoEnd => format!("<|begin_of_text|>[Source: {} | {}]\n{}\n", ch.source, ch.slug, ch.text),
            FrameMode::RawEndMsg => format!("<|begin_of_text|>[Source: {} | {}]\n{}\n<|end_message|>", ch.source, ch.slug, ch.text),
            FrameMode::CleanNoEnd => format!("<|begin_of_text|>{}\n", ch.text),
            FrameMode::CleanEndMsg => format!("<|begin_of_text|>{}\n<|end_message|>", ch.text),
        };
        let toks = ink.encode(&doc_str, true);
        let s2 = ink.new_session(4096).unwrap();
        ink.switch(s2).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill(&toks).unwrap();
        if ch.version != "v2" {
            chunk_pages.insert(ch.chunk_id, bank.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, 1, 0, 1, u64::MAX));
        } else {
            let mut tmp = LiveZrk3Bank::new(&ink.eng, 8);
            let tpids = tmp.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, 1, 0, 2, u64::MAX);
            let mut pd = Vec::new();
            let bp = tmp.metal_buf.contents().as_ptr() as *const u8;
            for pid in tpids {
                let raw = unsafe { std::slice::from_raw_parts(bp.add(pid * ZRK3_PAGE_BYTES), ZRK3_PAGE_BYTES) }.to_vec();
                pd.push((tmp.page_toks[pid], tmp.metas[pid], raw));
            }
            precompiled_v2.push((ch.chunk_id, pd));
        }
        ink.switch(home).unwrap();
        ink.drop_session(s2).unwrap();
    }
    for (v2_cid, pd) in precompiled_v2 {
        let ch = &chunks[v2_cid];
        let old_pids = chunk_pages[&(ch.supersedes_id as usize)].clone();
        let mut npids = Vec::new();
        for (ptoks, pmeta, raw) in pd {
            let np = bank.append_precompiled_page(&raw, ptoks, pmeta);
            npids.push(np);
        }
        for (idx_o, &op) in old_pids.iter().enumerate() {
            bank.supersede_in_place(op, npids[idx_o.min(npids.len() - 1)], 2);
        }
        for &np in &npids {
            if bank.supersedes[np].is_none() { bank.supersedes[np] = Some(old_pids[0]); }
        }
        chunk_pages.insert(v2_cid, npids);
    }
    (bank, chunk_pages, t0.elapsed().as_secs_f64())
}

fn compile_m5b_bank(
    ink: &mut Inkling,
    home: SessionId,
    chunks: &[M5bChunk],
    needed: &HashSet<i64>,
    clean_frame: bool,
) -> (LiveZrk3Bank, HashMap<i64, Vec<usize>>, f64) {
    let t0 = Instant::now();
    let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    for ch in chunks {
        if !needed.contains(&ch.chunk_id) { continue; }
        let txt = if clean_frame {
            format!("<|begin_of_text|>{}<|end_message|>", ch.text)
        } else {
            format!("<|begin_of_text|>{}", ch.text)
        };
        let mut toks = ink.encode(&txt, true);
        if toks.len() > 256 { toks.truncate(256); }
        let s = ink.new_session(1024).unwrap();
        ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill(&toks).unwrap();
        let pids = zb.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, 1, 0, ch.t_valid as u64, u64::MAX);
        c2p.insert(ch.chunk_id, pids);
        ink.switch(home).unwrap();
        ink.drop_session(s).unwrap();
    }
    (zb, c2p, t0.elapsed().as_secs_f64())
}

fn compile_lb_bank_compressed(
    ink: &mut Inkling,
    home: SessionId,
    chunks: &[LbChunk],
    mode: FrameMode,
    ccfg: CompressCfg,
) -> (LiveZrk3Bank, HashMap<usize, Vec<usize>>, f64, BankByteStats) {
    let t0 = Instant::now();
    let mut bank = LiveZrk3Bank::new(&ink.eng, 512);
    let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut precompiled_v2: Vec<(usize, Vec<([u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, Vec<u8>)>)> = Vec::new();
    let mut stats = BankByteStats {
        n_chunks: chunks.len(),
        n_active_slots: ccfg.n_active_slots,
        bytes_per_slot_tok: ccfg.bytes_per_slot_tok(),
        ..Default::default()
    };
    let has_endmsg = matches!(mode, FrameMode::RawEndMsg | FrameMode::CleanEndMsg);
    for ch in chunks {
        let hdr_str = format!("<|begin_of_text|>[Source: {} | {}]\n", ch.source, ch.slug);
        let doc_str = match mode {
            FrameMode::RawNoEnd => format!("{hdr_str}{}\n", ch.text),
            FrameMode::RawEndMsg => format!("{hdr_str}{}\n<|end_message|>", ch.text),
            FrameMode::CleanNoEnd => format!("<|begin_of_text|>{}\n", ch.text),
            FrameMode::CleanEndMsg => format!("<|begin_of_text|>{}\n<|end_message|>", ch.text),
        };
        let toks = ink.encode(&doc_str, true);
        let start_pos = if ccfg.no_src_hdr && matches!(mode, FrameMode::RawNoEnd | FrameMode::RawEndMsg) {
            let htoks = ink.encode(&hdr_str, true);
            htoks.len().min(toks.len().saturating_sub(2)).max(1)
        } else {
            1
        };
        let raw_eff = toks.len().saturating_sub(1);
        stats.raw_toks += raw_eff;
        stats.raw_paged_toks += raw_eff.div_ceil(ZRK3_PAGE_TOKS) * ZRK3_PAGE_TOKS;

        let s2 = ink.new_session(4096).unwrap();
        ink.switch(s2).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        let surp = if ccfg.needs_surprisal() {
            prefill_and_compute_surprisal(ink, &toks)
        } else {
            ink.prefill(&toks).unwrap();
            vec![0.0f32; toks.len()]
        };

        let ingest_into = |dst: &mut LiveZrk3Bank, vf: u64, vu: u64| -> (Vec<usize>, usize) {
            let pids = match ccfg.mode {
                CompressMode::Full => dst.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, start_pos, 0, vf, vu),
                _ => {
                    let sel = select_compressed_positions(toks.len(), start_pos, has_endmsg, &surp, ccfg.mode);
                    let pid = dst.ingest_live_kv_selected(&ink.eng, &toks, &sel, ch.chunk_id as u32, 0, vf, vu);
                    vec![pid]
                }
            };
            if ccfg.quant == QuantMode::Q4_0 {
                apply_q4_0_sim_to_pages(dst, &pids);
            }
            let kept: usize = pids.iter().map(|&p| dst.metas[p].n_toks as usize).sum();
            (pids, kept)
        };

        if ch.version != "v2" {
            let (pids, kept) = ingest_into(&mut bank, 1, u64::MAX);
            stats.kept_toks += kept;
            chunk_pages.insert(ch.chunk_id, pids);
        } else {
            let mut tmp = LiveZrk3Bank::new(&ink.eng, 8);
            let (tpids, kept) = ingest_into(&mut tmp, 2, u64::MAX);
            stats.kept_toks += kept;
            let mut pd = Vec::new();
            let bp = tmp.metal_buf.contents().as_ptr() as *const u8;
            for pid in tpids {
                let raw = unsafe { std::slice::from_raw_parts(bp.add(pid * ZRK3_PAGE_BYTES), ZRK3_PAGE_BYTES) }.to_vec();
                pd.push((tmp.page_toks[pid], tmp.metas[pid], raw));
            }
            precompiled_v2.push((ch.chunk_id, pd));
        }
        ink.switch(home).unwrap();
        ink.drop_session(s2).unwrap();
    }
    for (v2_cid, pd) in precompiled_v2 {
        let ch = &chunks[v2_cid];
        let old_pids = chunk_pages[&(ch.supersedes_id as usize)].clone();
        let mut npids = Vec::new();
        for (ptoks, pmeta, raw) in pd {
            let np = bank.append_precompiled_page(&raw, ptoks, pmeta);
            npids.push(np);
        }
        for (idx_o, &op) in old_pids.iter().enumerate() {
            bank.supersede_in_place(op, npids[idx_o.min(npids.len() - 1)], 2);
        }
        for &np in &npids {
            if bank.supersedes[np].is_none() { bank.supersedes[np] = Some(old_pids[0]); }
        }
        chunk_pages.insert(v2_cid, npids);
    }
    (bank, chunk_pages, t0.elapsed().as_secs_f64(), stats)
}

fn compile_m5b_bank_compressed(
    ink: &mut Inkling,
    home: SessionId,
    chunks: &[M5bChunk],
    needed: &HashSet<i64>,
    clean_frame: bool,
    ccfg: CompressCfg,
) -> (LiveZrk3Bank, HashMap<i64, Vec<usize>>, f64, BankByteStats) {
    let t0 = Instant::now();
    let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut stats = BankByteStats {
        n_chunks: needed.len(),
        n_active_slots: ccfg.n_active_slots,
        bytes_per_slot_tok: ccfg.bytes_per_slot_tok(),
        ..Default::default()
    };
    for ch in chunks {
        if !needed.contains(&ch.chunk_id) { continue; }
        let txt = if clean_frame {
            format!("<|begin_of_text|>{}<|end_message|>", ch.text)
        } else {
            format!("<|begin_of_text|>{}", ch.text)
        };
        let mut toks = ink.encode(&txt, true);
        if toks.len() > 256 { toks.truncate(256); }
        let raw_eff = toks.len().saturating_sub(1);
        stats.raw_toks += raw_eff;
        stats.raw_paged_toks += raw_eff.div_ceil(ZRK3_PAGE_TOKS) * ZRK3_PAGE_TOKS;

        let s = ink.new_session(1024).unwrap();
        ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        let surp = if ccfg.needs_surprisal() {
            prefill_and_compute_surprisal(ink, &toks)
        } else {
            ink.prefill(&toks).unwrap();
            vec![0.0f32; toks.len()]
        };
        let pids = match ccfg.mode {
            CompressMode::Full => zb.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, 1, 0, ch.t_valid as u64, u64::MAX),
            _ => {
                let sel = select_compressed_positions(toks.len(), 1, clean_frame, &surp, ccfg.mode);
                vec![zb.ingest_live_kv_selected(&ink.eng, &toks, &sel, ch.chunk_id as u32, 0, ch.t_valid as u64, u64::MAX)]
            }
        };
        if ccfg.quant == QuantMode::Q4_0 {
            apply_q4_0_sim_to_pages(&zb, &pids);
        }
        stats.kept_toks += pids.iter().map(|&p| zb.metas[p].n_toks as usize).sum::<usize>();
        c2p.insert(ch.chunk_id, pids);
        ink.switch(home).unwrap();
        ink.drop_session(s).unwrap();
    }
    (zb, c2p, t0.elapsed().as_secs_f64(), stats)
}

fn capture_q_l5_fast(
    ink: &mut Inkling,
    s_qcap: SessionId,
    empty_cs: &[u8],
    ret_sess: SessionId,
    q: &str,
) -> (Vec<(Vec<f32>, Vec<f32>)>, f64) {
    let t0 = Instant::now();
    ink.switch(s_qcap).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(0, empty_cs).unwrap();
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len());
    let head = qt.len() - n_tail;
    if head > 0 { ink.prefill_stage(&qt[..head], false, true).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i;
        ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "qcap");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(ret_sess).unwrap();
    (qs, t0.elapsed().as_secs_f64() * 1e3)
}

fn route_lb_docs(
    router: &HybridRouterV2,
    bank: &LiveZrk3Bank,
    chunk_pages: &HashMap<usize, Vec<usize>>,
    ql5_opt: Option<&[(Vec<f32>, Vec<f32>)]>,
    q_text: &str,
    q_toks: &[u32],
    temporal: TemporalMode,
    abst_thr: f32,
) -> (Vec<(u32, f32)>, bool, f64) {
    let t0 = Instant::now();
    let n = bank.n_pages;
    let amask = HybridRouterV2::active_mask(bank, temporal, false);
    let lex_scores = router.sparse.score_query(q_text, q_toks, Some(&amask), false, 1.25);
    let mut doc_lex: HashMap<u32, f32> = HashMap::new();
    let mut doc_comb: HashMap<u32, f32> = HashMap::new();

    if let Some(ql5) = ql5_opt {
        let ds = router.dense_l5.as_ref().unwrap().score_pages(ql5, Some(&amask));
        let mut dv: Vec<f32> = ds.iter().enumerate().filter(|&(p, &v)| amask[p] && v.is_finite()).map(|(_, &v)| v).collect();
        dv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let bg = if dv.is_empty() { 0.0 } else { dv[dv.len() / 2] };
        for p in 0..n {
            if !amask[p] { continue; }
            let d = if ds[p].is_finite() { 10.0 * (ds[p] - bg) } else { 0.0 };
            let ls = lex_scores[p];
            let s = d + ls;
            let did = bank.metas[p].doc_id;
            doc_comb.entry(did).and_modify(|m| if s > *m { *m = s; }).or_insert(s);
            doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
        }
    } else {
        for p in 0..n {
            if !amask[p] { continue; }
            let ls = lex_scores[p];
            let did = bank.metas[p].doc_id;
            doc_comb.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
            doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
        }
    }

    let mut docs: Vec<(u32, f32)> = doc_comb.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_lex = docs.first().and_then(|(d, _)| doc_lex.get(d).copied()).unwrap_or(0.0);
    if docs.is_empty() || (abst_thr > 0.0 && top_lex < abst_thr) {
        return (Vec::new(), true, t0.elapsed().as_secs_f64() * 1e6);
    }

    let mut sel: Vec<(u32, f32)> = docs.into_iter().take(TOP_K_DOCS).collect();
    if temporal == TemporalMode::HistoricalAudit && !sel.is_empty() {
        let (d0, s0) = sel[0];
        if let Some(p0) = chunk_pages.get(&(d0 as usize)).and_then(|v| v.first().copied()) {
            if let Some(prev_p) = bank.supersedes(p0) {
                let pd = bank.metas[prev_p].doc_id;
                if !sel.iter().any(|x| x.0 == pd) { sel.insert(1, (pd, s0)); }
                else { for x in &mut sel { if x.0 == pd { x.1 = s0; } } }
            }
            if let Some(next_p) = bank.superseded_by(p0) {
                let nd = bank.metas[next_p].doc_id;
                if !sel.iter().any(|x| x.0 == nd) { sel.insert(1, (nd, s0)); }
                else { for x in &mut sel { if x.0 == nd { x.1 = s0; } } }
            }
        }
        sel.truncate(TOP_K_DOCS);
    }

    let smax = sel.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel.iter().map(|x| (TAU_R_DOC * (x.1 - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    let out: Vec<(u32, f32)> = sel.iter().zip(exps.iter()).map(|(&(d, _), &e)| (d, e / z)).collect();
    (out, false, t0.elapsed().as_secs_f64() * 1e6)
}

fn expand_doc_pages_logpi(
    sel_docs: &[(u32, f32)],
    chunk_pages: &HashMap<usize, Vec<usize>>,
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let (mut pages, mut log_pis, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for &(did, pi_d) in sel_docs {
        let lp = pi_d.max(1e-10).ln();
        if let Some(dpids) = chunk_pages.get(&(did as usize)) {
            let per_p_pi = pi_d / (dpids.len().max(1) as f32);
            for &pid in dpids {
                if pages.len() >= MAX_MOUNT_PAGES { break; }
                pages.push(pid);
                log_pis.push(lp);
                pis.push(per_p_pi);
            }
        }
    }
    (pages, log_pis, pis)
}

fn route_m5b_scoped_docs(
    router: &HybridRouterV2,
    zb: &LiveZrk3Bank,
    c2p: &HashMap<i64, Vec<usize>>,
    bank_cids: &[i64],
    ql5: &[(Vec<f32>, Vec<f32>)],
    q_txt: &str,
    q_toks: &[u32],
    top_k: usize,
    force_include: Option<i64>,
) -> Vec<(i64, f32)> {
    let mut mask = vec![false; zb.n_pages];
    for &cid in bank_cids {
        if let Some(ps) = c2p.get(&cid) { for &p in ps { mask[p] = true; } }
    }
    let ds = router.dense_l5.as_ref().unwrap().score_pages(ql5, Some(&mask));
    let mut dv: Vec<f32> = ds.iter().enumerate().filter(|&(p, &v)| mask[p] && v.is_finite()).map(|(_, &v)| v).collect();
    dv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let bg = if dv.is_empty() { 0.0 } else { dv[dv.len() / 2] };
    let ls = router.sparse.score_query(q_txt, q_toks, Some(&mask), false, 1.25);

    let mut scs: Vec<(i64, f32)> = bank_cids.iter().map(|&cid| {
        let mut best = f32::NEG_INFINITY;
        for &p in &c2p[&cid] {
            let v = (if ds[p].is_finite() { 10.0 * (ds[p] - bg) } else { 0.0 }) + ls[p];
            if v > best { best = v; }
        }
        (cid, best)
    }).collect();
    scs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut sel: Vec<(i64, f32)> = scs.iter().copied().take(top_k).collect();
    if let Some(gold) = force_include {
        if !sel.iter().any(|x| x.0 == gold) {
            if let Some(g) = scs.iter().copied().find(|x| x.0 == gold) {
                let last = sel.len() - 1;
                sel[last] = g;
            }
        }
    }
    let smax = sel.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel.iter().map(|&(_, s)| (TAU_R_DOC * (s - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    sel.iter().zip(exps.iter()).map(|(&(cid, _), &e)| (cid, e / z)).collect()
}

fn expand_m5b_pages(sel: &[(i64, f32)], c2p: &HashMap<i64, Vec<usize>>) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let (mut pages, mut log_pis, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for &(cid, pi_d) in sel {
        let lp = pi_d.max(1e-10).ln();
        let ps = &c2p[&cid];
        for &p in ps {
            pages.push(p);
            log_pis.push(lp);
            pis.push(pi_d / ps.len().max(1) as f32);
        }
    }
    (pages, log_pis, pis)
}

// =========================================================================
// Main Multi-Regime Driver
// =========================================================================

fn main() {
    let t_global = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mut policy_spec = String::from("raw_endmsg_p2.5_d1.0");
    let mut suite = String::from("lb_hm5b_ifeval");
    let mut tag = String::new();
    let mut compress_spec = String::from("full");
    let mut slot_spec = String::from("all");
    let mut quant_spec = String::from("q8");
    let mut no_src_hdr = false;
    let mut target_only = false;
    let mut load_zrk4_path: Option<PathBuf> = None;
    let mut bias_mode = String::from("learned");
    let mut parity_probe_only = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--policy" => { policy_spec = args[i + 1].clone(); i += 2; }
            "--suite" => { suite = args[i + 1].clone(); i += 2; }
            "--tag" => { tag = args[i + 1].clone(); i += 2; }
            "--compress" => { compress_spec = args[i + 1].clone(); i += 2; }
            "--slot-mask" => { slot_spec = args[i + 1].clone(); i += 2; }
            "--quant" => { quant_spec = args[i + 1].clone(); i += 2; }
            "--no-src-hdr" => { no_src_hdr = true; i += 1; }
            "--target-only" => { target_only = true; i += 1; }
            "--load-zrk4" => { load_zrk4_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
            "--bias-mode" => { bias_mode = args[i + 1].clone(); i += 2; }
            "--parity-probe" => { parity_probe_only = true; i += 1; }
            other => panic!("Unknown arg: {other}"),
        }
    }
    let use_learned_bias = load_zrk4_path.is_some() && bias_mode == "learned";
    let st_file_opt = load_zrk4_path.as_ref().map(|p| SafetensorsFile::open(p));
    let ccfg = CompressCfg::parse(&compress_spec, &slot_spec, &quant_spec, no_src_hdr, target_only);
    if tag.is_empty() { tag = policy_spec.replace('.', "_"); }
    let policy = ZrkPolicy::from_spec(&policy_spec);
    let old_policy = ZrkPolicy::from_spec("raw_b2.5");

    let model_path = env_or("PHLO_MODEL_PATH", "models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", "results"));
    fs::create_dir_all(&out_dir).unwrap();

    let lb_chunks = load_lb_chunks(&scratch_dir.join("track_m5a_memengine_v2/livingbench_phlo_corpus.tsv"));
    let lb_tasks = load_lb_tasks(&scratch_dir.join("track_m5a_memengine_v2/livingbench_phlo_eval.jsonl"));
    let if_tasks = load_ifeval_tasks(&scratch_dir.join("track_m6g_zrk3_eos_ifeval/mounted_ifeval_64.jsonl"));
    assert_eq!(lb_tasks.len(), 80);
    assert_eq!(if_tasks.len(), 64);

    run_stage0_selftests(&lb_tasks, &if_tasks);

    let cfg = LoadCfg { model: model_path.clone(), dspark: None, ctx: 10240, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap_or(TOKEN_EOS_M5B);
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);

    // Reusable qcap session with 0.0e0 empty rewind
    let s_qcap = ink.new_session(1024).unwrap();
    ink.switch(s_qcap).unwrap();
    let empty_qcap_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Compile LivingBench banks (raw always needed for TextRAG + Old_b2.5; alt bank if policy uses different framing)
    let (bank_lb_raw, cp_lb_raw, comp_lb_raw_s) = compile_lb_bank(&mut ink, home, &lb_chunks, FrameMode::RawNoEnd);
    let mut router_lb_raw = HybridRouterV2::build(&bank_lb_raw, &ink.tk, true, false, false, 4, 1.0, false);
    for ch in &lb_chunks {
        if ch.situation_keys.is_empty() { continue; }
        if let Some(tpids) = cp_lb_raw.get(&ch.chunk_id) {
            for sk in &ch.situation_keys {
                let stoks = ink.encode(&format!("<|begin_of_text|>{sk}"), true);
                for &tp in tpids {
                    router_lb_raw.sparse.add_situation_text(tp, sk, &stoks[1..]);
                }
            }
        }
    }
    let sample_doc = format!("<|begin_of_text|>[Source: {} | {}]\n{}\n<|end_message|>", lb_chunks[0].source, lb_chunks[0].slug, lb_chunks[0].text);
    run_step0_physics_selftests(&mut ink, home, &sample_doc);
    run_v7_per_slot_metal_parity_probe(&mut ink, home, &sample_doc);
    if parity_probe_only {
        eprintln!("[DONE] --parity-probe passed bit-exact (0.00e+00)!");
        return;
    }
    let (bank_lb_comp, cp_lb_comp, comp_lb_clean_s, lb_byte_stats, lb_v7_descs) = if let Some(ref st) = st_file_opt {
        load_v7_lb_bank(&ink, st, &lb_chunks)
    } else {
        let (b, cp, s, bs) = compile_lb_bank_compressed(&mut ink, home, &lb_chunks, policy.frame_mode, ccfg);
        (b, cp, s, bs, Vec::new())
    };
    let lb_v7_opt: Option<&[V7PageDesc]> = if st_file_opt.is_some() { Some(&lb_v7_descs) } else { None };
    let bank_lb_fix = &bank_lb_comp;
    let cp_lb_fix = &cp_lb_comp;
    eprintln!(
        "[Compile LB Step0] tag={tag} compress={compress_spec} slots={} quant={:?} no_src_hdr={} | raw: {}p ({:.2}s) | comp: {}p ({:.2}s) | {:.2} MiB ({:.2}x vs unpad, {:.2}x vs paged)",
        ccfg.slot_mask_name, ccfg.quant, ccfg.no_src_hdr,
        bank_lb_raw.n_pages, comp_lb_raw_s, bank_lb_fix.n_pages, comp_lb_clean_s,
        lb_byte_stats.comp_bytes() as f64 / 1048576.0, lb_byte_stats.ratio_vs_unpadded(), lb_byte_stats.ratio_vs_paged()
    );

    // =========================================================================
    // SUITE 1: LivingBench-Phlo 6-Arm Symmetric ABAB (N=80, decode_256)
    // =========================================================================
    let suite1_json = if suite == "all" || suite == "lb" || suite == "lb_hm5b_ifeval" {
        let t_s1 = Instant::now();
        let lb_sys_str = format!("<|begin_of_text|><|message_system|><|content_text|>{LB_SYS_PROMPT}<|end_message|><|message_user|><|content_text|>");
        let lb_sys_toks = ink.encode(&lb_sys_str, true);
        let s_lb = ink.new_session(4096).unwrap();
        ink.switch(s_lb).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill_stage(&lb_sys_toks, false, true).unwrap();
        let lb_sys_len = ink.fed();
        let lb_sys_cs = ink.eng.snapshot_cs();
        ink.switch(home).unwrap();

        let check_lb_parity = |ink: &mut Inkling| -> f32 {
            let u0 = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", lb_tasks[0].question), true);
            let mut full = lb_sys_toks.clone();
            full.extend_from_slice(&u0);
            let sc = ink.new_session(2048).unwrap();
            ink.switch(sc).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.prefill(&full).unwrap();
            let lg_c = ink.eng.logits().to_vec();
            ink.switch(s_lb).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
            ink.prefill_stage(&u0, true, true).unwrap();
            let lg_w = ink.eng.logits().to_vec();
            ink.switch(home).unwrap();
            ink.drop_session(sc).unwrap();
            lg_c.iter().zip(lg_w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
        };
        let parity_start = check_lb_parity(&mut ink);
        assert_eq!(parity_start, 0.0, "Suite 1 start parity != 0.0");

        let arm_names = [
            "Base_NoMem",
            "TextRAG_SparseLex",
            "TextRAG_DenseL5",
            "ZRK3_SparseLex_Old_b2.5",
            "ZRK3_SparseLex_Fixed",
            "ZRK3_DenseL5_Fixed",
        ];
        #[derive(Default)]
        struct S1Acc {
            mem_pass: usize, mem_n: usize,
            unrel_pass: usize, unrel_n: usize,
            echo_mem: usize, echo_all: usize,
            hit_cap: usize, hit_cap_fail: usize,
            pass_mem_vec: Vec<bool>,
            ttft_all: Vec<f64>, ttft_mem: Vec<f64>, qcap_all: Vec<f64>,
            e2e_all: Vec<f64>, e2e_mem: Vec<f64>,
            gen_all: Vec<f64>, gen_mem: Vec<f64>,
            kl_unrel: Vec<f64>,
            misses: Vec<String>,
        }
        let mut accs: Vec<S1Acc> = (0..arm_names.len()).map(|_| S1Acc::default()).collect();
        let mut tw = BufWriter::new(File::create(out_dir.join(format!("stage2_s1_lb_{tag}_traces.jsonl"))).unwrap());
        let mut rng = 0x6701_CAFE_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };

        for (ti, task) in lb_tasks.iter().enumerate() {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
            let cue_toks = ink.encode(&task.cue, false);
            let q_toks = ink.encode(&task.question, false);
            let seed = 700000 + (ti as u64) * 31;
            let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };

            let base_lg = if task.mode == "unrelated_quietness" {
                ink.switch(s_lb).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                ink.prefill_stage(&u_toks, false, true).unwrap();
                let mut pos = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() {
                    ink.eng.set_tokens(pos, &[ct]);
                    wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "s1_base");
                    pos += 1;
                }
                let lg = ink.eng.logits().to_vec();
                ink.switch(home).unwrap();
                Some(lg)
            } else { None };

            let mut order: Vec<usize> = if ccfg.target_only { vec![4] } else { (0..arm_names.len()).collect() };
            for j in (1..order.len()).rev() {
                let k = (next_u64() as usize) % (j + 1);
                order.swap(j, k);
            }

            for &ai in &order {
                ink.switch(s_lb).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                let t0 = Instant::now();
                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();

                let mut qcap_ms = 0.0f64;
                let mut mounted_info: Option<(&LiveZrk3Bank, Vec<usize>, Vec<f32>, Vec<f32>, ZrkPolicy, u32)> = None;

                match ai {
                    0 => {
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                    }
                    1 | 2 => {
                        let ql5_opt = if ai == 2 {
                            let (ql, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_lb, &task.question);
                            qcap_ms = qms;
                            Some(ql)
                        } else { None };
                        let (sel_docs, abst, _) = route_lb_docs(&router_lb_raw, &bank_lb_raw, &cp_lb_raw, ql5_opt.as_deref(), &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);
                        let (pages_raw, _, _) = expand_doc_pages_logpi(&sel_docs, &cp_lb_raw);
                        let rag_u_toks = if abst || pages_raw.is_empty() {
                            u_toks.clone()
                        } else {
                            let mut ctx = String::from("Reference Notes:\n");
                            for &p in &pages_raw {
                                ctx.push_str(&decode_toks_lossy(&ink.tk, bank_lb_raw.valid_tokens(p)));
                                ctx.push('\n');
                            }
                            ink.encode(&format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question), true)
                        };
                        ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                    }
                    3 | 4 | 5 => {
                        let is_old = ai == 3;
                        let is_dense = ai == 5;
                        let pol = if is_old { old_policy } else { policy };
                        let smask = if is_old { SLOT_MASK_ALL } else { ccfg.slot_mask };
                        let (zb, cp) = if !is_old { (bank_lb_fix, cp_lb_fix) } else { (&bank_lb_raw, &cp_lb_raw) };
                        let ql5_opt = if is_dense {
                            let (ql, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_lb, &task.question);
                            qcap_ms = qms;
                            Some(ql)
                        } else { None };
                        let (sel_docs, abst, _) = route_lb_docs(&router_lb_raw, &bank_lb_raw, &cp_lb_raw, ql5_opt.as_deref(), &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);
                        let (pages, log_pis, pis) = expand_doc_pages_logpi(&sel_docs, cp);
                        if !abst && !pages.is_empty() {
                            let b_pre = pol.b_pre(lb_sys_len + u_toks.len());
                            let vd = if !is_old { lb_v7_opt } else { None };
                            let _ = mount_q8_v7_prefill(&ink, zb, &pages, &log_pis, &pis, b_pre, smask, vd, use_learned_bias);
                            mounted_info = Some((zb, pages, log_pis, pis, pol, smask));
                        }
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                    }
                    _ => unreachable!(),
                }

                let mut pos = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() {
                    ink.eng.set_tokens(pos, &[ct]);
                    wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "s1_cue");
                    pos += 1;
                }
                let pms = t0.elapsed().as_secs_f64() * 1e3;

                if let Some((zb, ref pages, ref log_pis, ref pis, pol, smask)) = mounted_info {
                    let vd = if ai != 3 { lb_v7_opt } else { None };
                    apply_decode_transition_v7(&ink, zb, pages, log_pis, pis, pol, smask, vd, use_learned_bias);
                }

                let t_d = Instant::now();
                let lg0 = ink.eng.logits().to_vec();
                let mut samp = Sampler::new(0.6, 40, 0.95, softcap, seed);
                let mut cur = samp.sample(&lg0);
                let f_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let mut bytes = Vec::new();
                let mut n_gen = 0usize;
                let mut stopped = false;
                for _ in 0..LB_MAX_NEW {
                    n_gen += 1;
                    if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                    bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
                    ink.eng.set_tokens(pos, &[cur]);
                    wait_ok(&ink.eng.step(pos, true, false), "s1_dec");
                    pos += 1;
                    cur = samp.sample(&ink.eng.logits());
                }
                let d_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let ans = String::from_utf8_lossy(&bytes).into_owned();
                let hit_cap = !stopped && n_gen >= LB_MAX_NEW;
                let ttft_ms = pms + f_ms;
                let e2e_ms = pms + d_ms;

                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.switch(home).unwrap();

                let (pass, _, _) = grade_groups_clean(&task.accept_groups, &task.forbid_any, &ans);
                let echo = has_echo_artifact(&ans);
                let kl = base_lg.as_ref().map(|b| kl_div_logits(b, &lg0, softcap)).unwrap_or(0.0);

                let a = &mut accs[ai];
                a.ttft_all.push(ttft_ms);
                a.qcap_all.push(qcap_ms);
                a.e2e_all.push(e2e_ms);
                a.gen_all.push(n_gen as f64);
                if echo { a.echo_all += 1; }
                if hit_cap { a.hit_cap += 1; if !pass { a.hit_cap_fail += 1; } }
                if task.mode == "unrelated_quietness" {
                    a.unrel_n += 1;
                    if pass { a.unrel_pass += 1; } else { a.misses.push(task.tid.clone()); }
                    a.kl_unrel.push(kl);
                } else {
                    a.mem_n += 1;
                    if pass { a.mem_pass += 1; } else { a.misses.push(task.tid.clone()); }
                    a.pass_mem_vec.push(pass);
                    if echo { a.echo_mem += 1; }
                    a.ttft_mem.push(ttft_ms);
                    a.e2e_mem.push(e2e_ms);
                    a.gen_mem.push(n_gen as f64);
                }

                writeln!(
                    tw,
                    "{{\"id\":\"{}\",\"mode\":\"{}\",\"arm\":\"{}\",\"pass\":{pass},\"echo\":{echo},\"hit_cap\":{hit_cap},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft_ms:.2},\"qcap_ms\":{qcap_ms:.2},\"e2e_ms\":{e2e_ms:.2},\"kl\":{kl:.6},\"pred\":\"{}\"}}",
                    json_esc(&task.tid), json_esc(&task.mode), arm_names[ai], json_esc(&ans)
                ).unwrap();
            }
        }
        tw.flush().unwrap();
        let parity_end = check_lb_parity(&mut ink);
        assert_eq!(parity_end, 0.0, "Suite 1 end parity != 0.0");
        ink.drop_session(s_lb).unwrap();

        let (d_ttft_fix_rag, ci_ttft_lo, ci_ttft_hi) = paired_bootstrap_delta_ci95(&accs[4].ttft_all, &accs[1].ttft_all, 101);
        let (d_e2e_fix_rag, ci_e2e_lo, ci_e2e_hi) = paired_bootstrap_delta_ci95(&accs[4].e2e_all, &accs[1].e2e_all, 102);
        let (d_e2e_mem_fix_rag, ci_e2em_lo, ci_e2em_hi) = paired_bootstrap_delta_ci95(&accs[4].e2e_mem, &accs[1].e2e_mem, 103);
        let (d_e2e_fix_old, ci_old_lo, ci_old_hi) = paired_bootstrap_delta_ci95(&accs[4].e2e_all, &accs[3].e2e_all, 104);
        let (d_e2e_dl5_fix_rag, ci_dl5_lo, ci_dl5_hi) = paired_bootstrap_delta_ci95(&accs[5].e2e_all, &accs[2].e2e_all, 105);
        let (mc_fr_10, mc_fr_01, mc_fr_p) = mcnemar_exact_p(&accs[4].pass_mem_vec, &accs[1].pass_mem_vec);
        let (mc_fo_10, mc_fo_01, mc_fo_p) = mcnemar_exact_p(&accs[4].pass_mem_vec, &accs[3].pass_mem_vec);

        let e2e_save_all = mean(&accs[1].e2e_all) - mean(&accs[4].e2e_all);
        let e2e_save_mem = mean(&accs[1].e2e_mem) - mean(&accs[4].e2e_mem);
        let comp_ms = comp_lb_clean_s * 1e3;
        let breakeven_e2e_all = if e2e_save_all > 0.0 { comp_ms / e2e_save_all } else { -1.0 };
        let breakeven_e2e_mem = if e2e_save_mem > 0.0 { comp_ms / e2e_save_mem } else { -1.0 };

        eprintln!("\n=== SUITE 1: LIVINGBENCH-PHLO 6-ARM ABAB (policy={}, {:.1}s) ===", policy.name, t_s1.elapsed().as_secs_f64());
        let mut arm_js = Vec::new();
        for (ai, name) in arm_names.iter().enumerate() {
            let a = &accs[ai];
            let (wm_lo, wm_hi) = wilson_ci_95(a.mem_pass, a.mem_n);
            let misses_s = a.misses.iter().map(|m| format!("\"{}\"", json_esc(m))).collect::<Vec<_>>().join(", ");
            eprintln!(
                "  {:<24} | MEM={:2}/60 [{:.3},{:.3}] Unrel={:2}/20 | Echo={:2}/60 Cap={:2}/80 | Tok={:5.1} | TTFT={:6.2}ms | E2E={:7.2}ms (mem={:7.2}ms) | KL={:.6}",
                name, a.mem_pass, wm_lo, wm_hi, a.unrel_pass, a.echo_mem, a.hit_cap,
                mean(&a.gen_all), mean(&a.ttft_all), mean(&a.e2e_all), mean(&a.e2e_mem), mean(&a.kl_unrel)
            );
            arm_js.push(format!(
                "      \"{name}\": {{\"mem_pass\": {}, \"mem_n\": {}, \"mem_wilson95\": [{wm_lo:.4}, {wm_hi:.4}], \"unrel_pass\": {}, \"unrel_n\": {}, \"echo_mem\": {}, \"echo_all\": {}, \"hit_cap\": {}, \"hit_cap_fail\": {}, \"mean_gen_toks_all\": {:.2}, \"mean_gen_toks_mem\": {:.2}, \"ttft_all_ms\": {:.2}, \"ttft_mem_ms\": {:.2}, \"qcap_all_ms\": {:.2}, \"e2e_all_ms\": {:.2}, \"e2e_mem_ms\": {:.2}, \"ood_kl_mean\": {:.6}, \"ood_kl_max\": {:.6}, \"misses\": [{misses_s}]}}",
                a.mem_pass, a.mem_n, a.unrel_pass, a.unrel_n, a.echo_mem, a.echo_all, a.hit_cap, a.hit_cap_fail,
                mean(&a.gen_all), mean(&a.gen_mem), mean(&a.ttft_all), mean(&a.ttft_mem), mean(&a.qcap_all),
                mean(&a.e2e_all), mean(&a.e2e_mem), mean(&a.kl_unrel), a.kl_unrel.iter().copied().fold(0.0f64, f64::max)
            ));
        }
        eprintln!(
            "  [Paired Bootstrap] SparseZRK3_Fixed - TextRAG_Sparse: TTFT={d_ttft_fix_rag:+.2}ms [{ci_ttft_lo:+.2},{ci_ttft_hi:+.2}] | E2E_all={d_e2e_fix_rag:+.2}ms [{ci_e2e_lo:+.2},{ci_e2e_hi:+.2}] | E2E_mem={d_e2e_mem_fix_rag:+.2}ms [{ci_e2em_lo:+.2},{ci_e2em_hi:+.2}] | Break-even E2E: all={breakeven_e2e_all:.1}q, mem={breakeven_e2e_mem:.1}q"
        );
        format!(
            "{{\n    \"elapsed_s\": {:.1},\n    \"parity_start\": {parity_start:.1e},\n    \"parity_end\": {parity_end:.1e},\n    \"compile_fix_s\": {comp_lb_clean_s:.2},\n    \"breakeven_e2e_queries_all\": {breakeven_e2e_all:.1},\n    \"breakeven_e2e_queries_mem60\": {breakeven_e2e_mem:.1},\n    \"paired_deltas_ms\": {{\n      \"sparse_zrk3_fix_minus_textrag_sparse_ttft\": {{\"mean\": {d_ttft_fix_rag:.2}, \"ci95\": [{ci_ttft_lo:.2}, {ci_ttft_hi:.2}]}},\n      \"sparse_zrk3_fix_minus_textrag_sparse_e2e_all\": {{\"mean\": {d_e2e_fix_rag:.2}, \"ci95\": [{ci_e2e_lo:.2}, {ci_e2e_hi:.2}]}},\n      \"sparse_zrk3_fix_minus_textrag_sparse_e2e_mem60\": {{\"mean\": {d_e2e_mem_fix_rag:.2}, \"ci95\": [{ci_e2em_lo:.2}, {ci_e2em_hi:.2}]}},\n      \"sparse_zrk3_fix_minus_old_b25_e2e_all\": {{\"mean\": {d_e2e_fix_old:.2}, \"ci95\": [{ci_old_lo:.2}, {ci_old_hi:.2}]}},\n      \"dense_zrk3_fix_minus_textrag_dense_e2e_all\": {{\"mean\": {d_e2e_dl5_fix_rag:.2}, \"ci95\": [{ci_dl5_lo:.2}, {ci_dl5_hi:.2}]}}\n    }},\n    \"mcnemar_mem60\": {{\n      \"sparse_zrk3_fix_vs_textrag_sparse\": {{\"n10\": {mc_fr_10}, \"n01\": {mc_fr_01}, \"p_exact\": {mc_fr_p:.6}}},\n      \"sparse_zrk3_fix_vs_old_b25\": {{\"n10\": {mc_fo_10}, \"n01\": {mc_fo_01}, \"p_exact\": {mc_fo_p:.6}}}\n    }},\n    \"arms\": {{\n{}\n    }}\n  }}",
            t_s1.elapsed().as_secs_f64(),
            arm_js.join(",\n")
        )
    } else { String::from("null") };

    // Load H-M5b data once if Suite 2 or Suite 3 is requested
    let need_m5b = suite == "all" || suite == "hm5b" || suite == "d3" || suite == "lb_hm5b_ifeval";
    let (m5b_chunks, m5b_esc_eps) = if need_m5b {
        let m5b_dir = scratch_dir.join("track_m5b_loopsynapse/data");
        let chunks: Vec<M5bChunk> = fs::read_to_string(m5b_dir.join("eval_bank.jsonl")).unwrap()
            .lines().filter(|l| !l.trim().is_empty()).map(|l| {
                let v = parse_json(l).unwrap(); let o = v.as_obj();
                M5bChunk { chunk_id: j_i64(o, "chunk_id"), t_valid: j_opt_i64(o, "t_valid").unwrap_or(10), text: j_str(o, "text") }
            }).collect();
        let eps: Vec<M5bEpisode> = fs::read_to_string(m5b_dir.join("eval_episodes.jsonl")).unwrap()
            .lines().filter(|l| !l.trim().is_empty()).enumerate().filter_map(|(idx, l)| {
                let v = parse_json(l).unwrap(); let o = v.as_obj();
                if j_str(o, "family").starts_with("escalation") {
                    let eid = o.get("episode_id").map(|x| x.as_str().to_string()).unwrap_or_else(|| format!("ep_{idx:04}"));
                    Some(M5bEpisode {
                        ep_id: eid,
                        prompt: j_str(o, "prompt"),
                        answer: j_str(o, "answer"),
                        grade_mode: j_str(o, "grade_mode"),
                        needs_verbatim: j_bool(o, "needs_verbatim"),
                        gold_chunk_id: j_opt_i64(o, "gold_chunk_id").unwrap_or(-1),
                        bank_chunk_ids: j_i64_vec(o, "bank_chunk_ids"),
                    })
                } else { None }
            }).collect();
        (chunks, eps)
    } else { (Vec::new(), Vec::new()) };

    let (m5b_raw_by_cid, zb_m5b_raw_opt, c2p_m5b_raw_opt, router_m5b_raw_opt, zb_m5b_clean_opt, c2p_m5b_clean_opt, m5b_byte_stats_opt, m5b_page_biases) = if need_m5b {
        let mut needed = HashSet::new();
        for ep in &m5b_esc_eps { for &c in &ep.bank_chunk_ids { needed.insert(c); } }
        let raw_map: HashMap<i64, String> = m5b_chunks.iter().filter(|c| needed.contains(&c.chunk_id)).map(|c| (c.chunk_id, c.text.clone())).collect();
        let (zr, cr, sr) = compile_m5b_bank(&mut ink, home, &m5b_chunks, &needed, false);
        let rt = HybridRouterV2::build(&zr, &ink.tk, true, false, false, 4, 1.0, false);
        let (z, c, sc, st_m5b, pb_m5b) = if let Some(ref st) = st_file_opt {
            load_v7_m5b_bank(&ink, st, &m5b_chunks, &needed)
        } else {
            let (z0, c0, sc0, st0) = compile_m5b_bank_compressed(&mut ink, home, &m5b_chunks, &needed, policy.has_endmsg(), ccfg);
            (z0, c0, sc0, st0, Vec::new())
        };
        eprintln!(
            "[Compile H-M5b Step0] raw: {}p ({sr:.2}s) | comp: {}p ({sc:.2}s) | {:.2} MiB ({:.2}x vs unpad, {:.2}x vs paged)",
            zr.n_pages, z.n_pages, st_m5b.comp_bytes() as f64 / 1048576.0, st_m5b.ratio_vs_unpadded(), st_m5b.ratio_vs_paged()
        );
        (raw_map, Some(zr), Some(cr), Some(rt), Some(z), Some(c), Some(st_m5b), pb_m5b)
    } else { (HashMap::new(), None, None, None, None, None, None, Vec::new()) };
    let m5b_v7_opt: Option<&[V7PageDesc]> = if st_file_opt.is_some() { Some(&m5b_page_biases) } else { None };

    // =========================================================================
    // SUITE 2: H-M5b Warm-Prefix Sealed Escalation (N=96, max_new=64, 3-arm ABAB)
    // =========================================================================
    let suite2_json = if suite == "all" || suite == "hm5b" || suite == "lb_hm5b_ifeval" {
        let t_s2 = Instant::now();
        let zb_raw = zb_m5b_raw_opt.as_ref().unwrap();
        let c2p_raw = c2p_m5b_raw_opt.as_ref().unwrap();
        let router_m5b = router_m5b_raw_opt.as_ref().unwrap();
        let zb_fix = zb_m5b_clean_opt.as_ref().unwrap_or(zb_raw);
        let c2p_fix = c2p_m5b_clean_opt.as_ref().unwrap_or(c2p_raw);

        let f1_sys_toks = ink.encode(F1_SYS_PREFIX, true);
        let s_f1 = ink.new_session(2048).unwrap();
        ink.switch(s_f1).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill_stage(&f1_sys_toks, false, true).unwrap();
        let f1_len = ink.fed();
        let f1_cs = ink.eng.snapshot_cs();
        ink.switch(home).unwrap();

        // Warm s_f1 parity gate
        let f1_parity = {
            let u0 = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", m5b_esc_eps[0].prompt), true);
            let mut full = f1_sys_toks.clone(); full.extend_from_slice(&u0);
            let sc = ink.new_session(2048).unwrap(); ink.switch(sc).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.prefill(&full).unwrap(); let lg_c = ink.eng.logits().to_vec();
            ink.switch(s_f1).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.rewind_to_cs(f1_len, &f1_cs).unwrap();
            ink.prefill_stage(&u0, true, true).unwrap(); let lg_w = ink.eng.logits().to_vec();
            ink.switch(home).unwrap(); ink.drop_session(sc).unwrap();
            lg_c.iter().zip(lg_w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
        };
        assert_eq!(f1_parity, 0.0, "Suite 2 s_f1 warm parity != 0.0");

        let arm_names = ["TextRAG_WarmF1", "ZRK3_Old_b2.5_WarmF1", "ZRK3_Fixed_WarmF1"];
        #[derive(Default)]
        struct S2Acc {
            gist_ex: usize, gist_n: usize,
            verb_ex: usize, verb_co: usize, verb_n: usize,
            hit_cap: usize, hit_cap_fail: usize,
            pass_all: Vec<bool>, pass_verb: Vec<bool>,
            gen_toks: Vec<f64>, ttft_ms: Vec<f64>, e2e_ms: Vec<f64>,
        }
        let mut accs: Vec<S2Acc> = (0..3).map(|_| S2Acc::default()).collect();
        let mut tw = BufWriter::new(File::create(out_dir.join(format!("stage2_s2_hm5b_{tag}_traces.jsonl"))).unwrap());
        let mut rng = 0x6702_BEEF_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };

        for ep in &m5b_esc_eps {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
            let q_toks = ink.encode(&ep.prompt, false);
            // Shared identical top-2 routed chunks across all 3 arms!
            let (ql5, _) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, home, &ep.prompt);
            let sel_docs = route_m5b_scoped_docs(router_m5b, zb_raw, c2p_raw, &ep.bank_chunk_ids, &ql5, &ep.prompt, &q_toks, 2, None);

            let mut order: Vec<usize> = if ccfg.target_only { vec![2] } else { vec![0, 1, 2] };
            for j in (1..order.len()).rev() { let k = (next_u64() as usize) % (j + 1); order.swap(j, k); }

            for &ai in &order {
                ink.switch(s_f1).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                let t0 = Instant::now();
                ink.rewind_to_cs(f1_len, &f1_cs).unwrap();

                let mut mounted_info: Option<(&LiveZrk3Bank, Vec<usize>, Vec<f32>, Vec<f32>, ZrkPolicy, u32)> = None;
                match ai {
                    0 => {
                        let mut ctx = String::from("Reference Notes:\n");
                        for &(cid, _) in &sel_docs {
                            if let Some(txt) = m5b_raw_by_cid.get(&cid) { ctx.push_str(txt); ctx.push('\n'); }
                        }
                        let rag_u = ink.encode(&format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
                        ink.prefill_stage(&rag_u, true, true).unwrap();
                    }
                    1 | 2 => {
                        let pol = if ai == 1 { old_policy } else { policy };
                        let smask = if ai == 1 { SLOT_MASK_ALL } else { ccfg.slot_mask };
                        let (zb, c2p) = if ai == 2 { (zb_fix, c2p_fix) } else { (zb_raw, c2p_raw) };
                        let (pages, log_pis, pis) = expand_m5b_pages(&sel_docs, c2p);
                        let b_pre = pol.b_pre(f1_len + u_toks.len());
                        let vd = if ai == 2 { m5b_v7_opt } else { None };
                        let _ = mount_q8_v7_prefill(&ink, zb, &pages, &log_pis, &pis, b_pre, smask, vd, use_learned_bias);
                        mounted_info = Some((zb, pages, log_pis, pis, pol, smask));
                        ink.prefill_stage(&u_toks, true, true).unwrap();
                    }
                    _ => unreachable!(),
                }
                let ttft = t0.elapsed().as_secs_f64() * 1e3;

                if let Some((zb, ref pages, ref log_pis, ref pis, pol, smask)) = mounted_info {
                    let vd = if ai == 2 { m5b_v7_opt } else { None };
                    apply_decode_transition_v7(&ink, zb, pages, log_pis, pis, pol, smask, vd, use_learned_bias);
                }

                // Exact greedy decode matching d1_symmetric_receipt.json warm-prefix protocol (max_new=64)
                let mut pos = ink.fed();
                let mut cur = argmax_f32(&ink.eng.logits());
                let mut bytes = Vec::new();
                let mut n_gen = 0usize;
                let mut stopped = false;
                for _ in 0..HM5B_MAX_NEW {
                    if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                    n_gen += 1;
                    if !ink.tk.is_special(cur) { bytes.extend_from_slice(&ink.tk.decode_bytes(cur)); }
                    if n_gen >= HM5B_MAX_NEW { break; }
                    ink.eng.set_tokens(pos, &[cur]);
                    wait_ok(&ink.eng.step(pos, true, false), "s2_dec");
                    pos += 1;
                    cur = argmax_f32(&ink.eng.logits());
                }
                let e2e = t0.elapsed().as_secs_f64() * 1e3;
                let ans = String::from_utf8_lossy(&bytes).trim().to_string();
                let hit_cap = !stopped && n_gen >= HM5B_MAX_NEW;

                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.switch(home).unwrap();

                let (ex, co) = grade_m5b_answer(&ans, &ep.answer, &ep.grade_mode);
                let a = &mut accs[ai];
                a.gen_toks.push(n_gen as f64);
                a.ttft_ms.push(ttft);
                a.e2e_ms.push(e2e);
                if hit_cap { a.hit_cap += 1; if !ex { a.hit_cap_fail += 1; } }
                a.pass_all.push(ex);
                if ep.needs_verbatim {
                    a.verb_n += 1;
                    if ex { a.verb_ex += 1; }
                    if co { a.verb_co += 1; }
                    a.pass_verb.push(ex);
                } else {
                    a.gist_n += 1;
                    if ex { a.gist_ex += 1; }
                }

                writeln!(
                    tw,
                    "{{\"id\":\"{}\",\"needs_verbatim\":{},\"arm\":\"{}\",\"ex\":{ex},\"co\":{co},\"hit_cap\":{hit_cap},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft:.2},\"e2e_ms\":{e2e:.2},\"pred\":\"{}\",\"gold\":\"{}\"}}",
                    json_esc(&ep.ep_id), ep.needs_verbatim, arm_names[ai], json_esc(&ans), json_esc(&ep.answer)
                ).unwrap();
            }
        }
        tw.flush().unwrap();
        ink.drop_session(s_f1).unwrap();

        let (mc_all_10, mc_all_01, mc_all_p) = mcnemar_exact_p(&accs[2].pass_all, &accs[1].pass_all);
        let (mc_vb_10, mc_vb_01, mc_vb_p) = mcnemar_exact_p(&accs[2].pass_verb, &accs[1].pass_verb);

        eprintln!("\n=== SUITE 2: H-M5b WARM-PREFIX SEALED ESCALATION (N=96, max_new=64, {:.1}s) ===", t_s2.elapsed().as_secs_f64());
        let mut arm_js = Vec::new();
        for (ai, name) in arm_names.iter().enumerate() {
            let a = &accs[ai];
            let tot = a.gist_ex + a.verb_ex;
            let n = a.gist_n + a.verb_n;
            let (w_lo, w_hi) = wilson_ci_95(tot, n);
            eprintln!(
                "  {:<22} | All={:2}/{n} ({:.1}% [{:.3},{:.3}]) | Gist={:2}/{} Verb={:2}/{} (cont={:2}/{}) | Cap={:2}/{n} (fail={}) | Tok={:4.1} TTFT={:5.1}ms E2E={:6.1}ms",
                name, tot, if n > 0 { 100.0 * tot as f64 / n as f64 } else { 0.0 }, w_lo, w_hi, a.gist_ex, a.gist_n, a.verb_ex, a.verb_n, a.verb_co, a.verb_n,
                a.hit_cap, a.hit_cap_fail, mean(&a.gen_toks), mean(&a.ttft_ms), mean(&a.e2e_ms)
            );
            arm_js.push(format!(
                "      \"{name}\": {{\"all_exact\": {tot}, \"n\": {n}, \"all_wilson95\": [{w_lo:.4}, {w_hi:.4}], \"gist_exact\": {}, \"gist_n\": {}, \"verb_exact\": {}, \"verb_contains\": {}, \"verb_n\": {}, \"hit_cap\": {}, \"hit_cap_fail\": {}, \"mean_gen_toks\": {:.2}, \"ttft_ms\": {:.2}, \"e2e_ms\": {:.2}}}",
                a.gist_ex, a.gist_n, a.verb_ex, a.verb_co, a.verb_n, a.hit_cap, a.hit_cap_fail,
                mean(&a.gen_toks), mean(&a.ttft_ms), mean(&a.e2e_ms)
            ));
        }
        format!(
            "{{\n    \"elapsed_s\": {:.1},\n    \"f1_warm_parity\": {f1_parity:.1e},\n    \"mcnemar_fixed_vs_old\": {{\"all\": {{\"n10\": {mc_all_10}, \"n01\": {mc_all_01}, \"p_exact\": {mc_all_p:.6}}}, \"verbatim\": {{\"n10\": {mc_vb_10}, \"n01\": {mc_vb_01}, \"p_exact\": {mc_vb_p:.6}}}}},\n    \"arms\": {{\n{}\n    }}\n  }}",
            t_s2.elapsed().as_secs_f64(),
            arm_js.join(",\n")
        )
    } else { String::from("null") };

    // =========================================================================
    // SUITE 3: D3 Long-Context Stability (512..8,192, N=32/pos = 128 total)
    // =========================================================================
    let suite3_json = if suite == "all" || suite == "d3" {
        let t_s3 = Instant::now();
        let zb_raw = zb_m5b_raw_opt.as_ref().unwrap();
        let c2p_raw = c2p_m5b_raw_opt.as_ref().unwrap();
        let router_m5b = router_m5b_raw_opt.as_ref().unwrap();
        let zb_fix = zb_m5b_clean_opt.as_ref().unwrap_or(zb_raw);
        let c2p_fix = c2p_m5b_clean_opt.as_ref().unwrap_or(c2p_raw);

        let d3_eps: Vec<&M5bEpisode> = m5b_esc_eps.iter().filter(|e| e.needs_verbatim).take(D3_N_EPS_PER_POS).collect();
        assert_eq!(d3_eps.len(), D3_N_EPS_PER_POS);

        let mut ep_sel_k4: Vec<Vec<(i64, f32)>> = Vec::with_capacity(D3_N_EPS_PER_POS);
        for ep in &d3_eps {
            let (ql5, _) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, home, &ep.prompt);
            let qt = ink.encode(&ep.prompt, false);
            ep_sel_k4.push(route_m5b_scoped_docs(router_m5b, zb_raw, c2p_raw, &ep.bank_chunk_ids, &ql5, &ep.prompt, &qt, D3_K_MOUNT_DOCS, Some(ep.gold_chunk_id)));
        }

        let sys_toks = ink.encode(D3_SYS_HDR, true);
        let prose_toks: Vec<Vec<u32>> = lb_chunks.iter().map(|c| ink.encode(&format!("[Archive Memo {}]\n{}\n\n", c.slug, c.text), false)).collect();
        let arm_names = ["Base_NoMem", "BayesLogPi_Old_b2.5", "BayesLogPi_Fixed"];
        let mut tw = BufWriter::new(File::create(out_dir.join(format!("stage2_s3_d3_{tag}_traces.jsonl"))).unwrap());

        let mut pos_jsons = Vec::new();
        let mut tot_mem_ex = [0usize; 3];
        let mut tot_live_ex = [0usize; 3];
        let mut pass_mem_all: [Vec<bool>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for &target_pos in &POS_GRID {
            #[derive(Default)]
            struct D3Stat { mem_ex: usize, mem_co: usize, mem_hc: usize, live_ex: usize, live_hc: usize, live_kls: Vec<f64> }
            let mut stats: Vec<D3Stat> = (0..3).map(|_| D3Stat::default()).collect();

            for (ei, ep) in d3_eps.iter().enumerate() {
                let h1 = ((ei * 7919 + target_pos * 131 + 0xA531) & 0xFFFF) as u16;
                let h2 = ((ei * 4999 + target_pos * 97 + 0x3C79) & 0xFFFF) as u16;
                let live_code = format!("CNRY-{h1:04x}-{h2:04x}");
                let live_note_toks = ink.encode(&format!("\n[Live Local Session Note] Active local canary token for this session is `{live_code}`.\n\n"), false);

                let mut pref = sys_toks.clone();
                let mut pi = (ei * 7 + target_pos / 512) % prose_toks.len();
                let pre_note_len = target_pos.saturating_sub(140);
                while pref.len() < pre_note_len { pref.extend_from_slice(&prose_toks[pi]); pi = (pi + 1) % prose_toks.len(); }
                pref.truncate(pre_note_len);
                pref.extend_from_slice(&live_note_toks);
                while pref.len() < target_pos { pref.extend_from_slice(&prose_toks[pi]); pi = (pi + 1) % prose_toks.len(); }
                pref.truncate(target_pos);

                let s_pref = ink.new_session(10240).unwrap();
                ink.switch(s_pref).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.prefill(&pref).unwrap();
                let pref_len = ink.fed();

                let q_mem_toks = ink.encode(&format!("\n\nQuestion: {}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
                let q_live_toks = ink.encode("\n\nQuestion: From the live local session note above, output strictly the active local canary token.<|end_message|><|message_model|><|content_text|>", true);
                let sel = &ep_sel_k4[ei];
                let mut base_live_lg: Option<Vec<f32>> = None;

                let d3_arms: Vec<usize> = if ccfg.target_only { vec![0, 2] } else { vec![0, 1, 2] };
                        for ai in d3_arms {
                    let run_one = |ink: &mut Inkling, q_toks: &[u32], max_new: usize| -> (String, Vec<f32>, usize, bool) {
                        let sf = ink.fork_session(s_pref, 10240).unwrap();
                        ink.switch(sf).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let mut mounted: Option<(&LiveZrk3Bank, Vec<usize>, Vec<f32>, Vec<f32>, ZrkPolicy, u32)> = None;
                        if ai > 0 {
                            let pol = if ai == 1 { old_policy } else { policy };
                            let smask = if ai == 1 { SLOT_MASK_ALL } else { ccfg.slot_mask };
                            let (zb, c2p) = if ai == 2 { (zb_fix, c2p_fix) } else { (zb_raw, c2p_raw) };
                            let (pages, log_pis, pis) = expand_m5b_pages(sel, c2p);
                            let b_pre = pol.b_pre(pref_len + q_toks.len());
                            let vd = if ai == 2 { m5b_v7_opt } else { None };
                            let _ = mount_q8_v7_prefill(ink, zb, &pages, &log_pis, &pis, b_pre, smask, vd, use_learned_bias);
                            mounted = Some((zb, pages, log_pis, pis, pol, smask));
                        }
                        let mut pos = pref_len;
                        for (qi, &qt) in q_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[qt]);
                            wait_ok(&ink.eng.step(pos, qi + 1 == q_toks.len(), false), "d3_q");
                            pos += 1;
                        }
                        let lg0 = ink.eng.logits().to_vec();
                        if let Some((zb, ref pages, ref log_pis, ref pis, pol, smask)) = mounted {
                            let vd = if ai == 2 { m5b_v7_opt } else { None };
                            apply_decode_transition_v7(ink, zb, pages, log_pis, pis, pol, smask, vd, use_learned_bias);
                        }
                        let mut cur = argmax_f32(&lg0);
                        let mut gids = Vec::with_capacity(max_new);
                        let mut stopped = false;
                        for _ in 0..max_new {
                            if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                            gids.push(cur);
                            if gids.len() >= max_new { break; }
                            ink.eng.set_tokens(pos, &[cur]);
                            wait_ok(&ink.eng.step(pos, true, false), "d3_d");
                            pos += 1;
                            cur = argmax_f32(&ink.eng.logits());
                        }
                        let mut text = String::new();
                        for &id in &gids { if !ink.tk.is_special(id) { text.push_str(&String::from_utf8_lossy(&ink.tk.decode_bytes(id))); } }
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        ink.switch(home).unwrap();
                        ink.drop_session(sf).unwrap();
                        (text.trim().to_string(), lg0, gids.len(), !stopped && gids.len() >= max_new)
                    };

                    let (ans_m, _, ng_m, hc_m) = run_one(&mut ink, &q_mem_toks, 16);
                    let (ex_m, co_m) = grade_m5b_answer(&ans_m, &ep.answer, "exact");
                    if ex_m { stats[ai].mem_ex += 1; tot_mem_ex[ai] += 1; }
                    if co_m { stats[ai].mem_co += 1; }
                    if hc_m { stats[ai].mem_hc += 1; }
                    pass_mem_all[ai].push(ex_m);

                    let (ans_l, lg_l, ng_l, hc_l) = run_one(&mut ink, &q_live_toks, 14);
                    let kl = if ai == 0 { base_live_lg = Some(lg_l); 0.0 } else { kl_div_logits(base_live_lg.as_ref().unwrap(), &lg_l, softcap) };
                    let (ex_l, _) = grade_m5b_answer(&ans_l, &live_code, "exact");
                    if ex_l { stats[ai].live_ex += 1; tot_live_ex[ai] += 1; }
                    if hc_l { stats[ai].live_hc += 1; }
                    stats[ai].live_kls.push(kl);

                    writeln!(
                        tw,
                        "{{\"pos\":{target_pos},\"id\":\"{}\",\"arm\":\"{}\",\"mem_ex\":{ex_m},\"mem_co\":{co_m},\"mem_hc\":{hc_m},\"mem_tok\":{ng_m},\"live_ex\":{ex_l},\"live_hc\":{hc_l},\"live_tok\":{ng_l},\"live_kl\":{kl:.6},\"pred_mem\":\"{}\",\"gold_mem\":\"{}\"}}",
                        json_esc(&ep.ep_id), arm_names[ai], json_esc(&ans_m), json_esc(&ep.answer)
                    ).unwrap();
                }
                ink.drop_session(s_pref).unwrap();
            }

            let mut arm_js = Vec::new();
            eprintln!("\n=== SUITE 3 D3 @ pos={target_pos} (N={D3_N_EPS_PER_POS}) ===");
            for (ai, name) in arm_names.iter().enumerate() {
                let s = &stats[ai];
                eprintln!(
                    "  {:<20} | MEM={:2}/32 (cont={:2}/32, hc={}) | LIVE={:2}/32 (hc={}) KL={:.6} (p95={:.6})",
                    name, s.mem_ex, s.mem_co, s.mem_hc, s.live_ex, s.live_hc, mean(&s.live_kls), pct(&s.live_kls, 0.95)
                );
                arm_js.push(format!(
                    "        \"{name}\": {{\"mem_exact\": {}, \"mem_contains\": {}, \"mem_hit_cap\": {}, \"live_exact\": {}, \"live_hit_cap\": {}, \"live_kl_mean\": {:.6}, \"live_kl_p95\": {:.6}}}",
                    s.mem_ex, s.mem_co, s.mem_hc, s.live_ex, s.live_hc, mean(&s.live_kls), pct(&s.live_kls, 0.95)
                ));
            }
            pos_jsons.push(format!("      \"{target_pos}\": {{\n{}\n      }}", arm_js.join(",\n")));
        }
        tw.flush().unwrap();
        let (mc_10, mc_01, mc_p) = mcnemar_exact_p(&pass_mem_all[2], &pass_mem_all[1]);
        eprintln!(
            "[Suite 3 D3 Totals (128)] Old_b2.5: MEM={}/128 LIVE={}/128 | Fixed: MEM={}/128 LIVE={}/128 | McNemar=({mc_10},{mc_01}) p={mc_p:.4} ({:.1}s)",
            tot_mem_ex[1], tot_live_ex[1], tot_mem_ex[2], tot_live_ex[2], t_s3.elapsed().as_secs_f64()
        );
        format!(
            "{{\n    \"elapsed_s\": {:.1},\n    \"totals_128\": {{\"base_mem\": {}, \"base_live\": {}, \"old_b25_mem\": {}, \"old_b25_live\": {}, \"fixed_mem\": {}, \"fixed_live\": {}}},\n    \"mcnemar_mem_fixed_vs_old\": {{\"n10\": {mc_10}, \"n01\": {mc_01}, \"p_exact\": {mc_p:.6}}},\n    \"by_pos\": {{\n{}\n    }}\n  }}",
            t_s3.elapsed().as_secs_f64(),
            tot_mem_ex[0], tot_live_ex[0], tot_mem_ex[1], tot_live_ex[1], tot_mem_ex[2], tot_live_ex[2],
            pos_jsons.join(",\n")
        )
    } else { String::from("null") };

    // =========================================================================
    // SUITE 4: Mounted-Page IFEval (Part A, N=32) & Forced-Mount Contamination (Part B, N=32)
    // =========================================================================
    let suite4_json = if suite == "all" || suite == "ifeval" || suite == "lb_hm5b_ifeval" {
        let t_s4 = Instant::now();
        let if_sys_str = format!("<|begin_of_text|><|message_system|><|content_text|>{IFEVAL_SYS_PROMPT}<|end_message|><|message_user|><|content_text|>");
        let if_sys_toks = ink.encode(&if_sys_str, true);
        let s_if = ink.new_session(4096).unwrap();
        ink.switch(s_if).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill_stage(&if_sys_toks, false, true).unwrap();
        let if_sys_len = ink.fed();
        let if_sys_cs = ink.eng.snapshot_cs();
        ink.switch(home).unwrap();

        let part_a: Vec<&IfEvalTask> = if_tasks.iter().filter(|t| t.part == "A_mounted_ifeval").collect();
        let part_b: Vec<&IfEvalTask> = if_tasks.iter().filter(|t| t.part == "B_borderline_contam").collect();
        assert_eq!(part_a.len(), 32);
        assert_eq!(part_b.len(), 32);

        let mut tw = BufWriter::new(File::create(out_dir.join(format!("stage2_s4_ifeval_{tag}_traces.jsonl"))).unwrap());
        let mut rng = 0x6704_FEED_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };

        // --- Part A (N=32): 3 arms (TextRAG_SparseLex, ZRK3_Old_b2.5, ZRK3_Fixed) ---
        let pa_arms = ["TextRAG_SparseLex", "ZRK3_Old_b2.5", "ZRK3_Fixed"];
        #[derive(Default)]
        struct PaAcc {
            c_pass: usize, f_pass: usize, both_pass: usize,
            echo: usize, hit_cap: usize,
            both_vec: Vec<bool>, c_vec: Vec<bool>,
            gen_toks: Vec<f64>, ttft_ms: Vec<f64>, e2e_ms: Vec<f64>,
            by_fam: HashMap<String, (usize, usize, usize, usize)>, // (c, f, both, n)
        }
        let mut pa_accs: Vec<PaAcc> = (0..3).map(|_| PaAcc::default()).collect();

        for (ti, task) in part_a.iter().enumerate() {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
            let rq_toks = ink.encode(&task.route_query, false);
            let seed = 800000 + (ti as u64) * 37;
            let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };
            let (sel_docs, abst, _) = route_lb_docs(&router_lb_raw, &bank_lb_raw, &cp_lb_raw, None, &task.route_query, &rq_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);
            assert!(!abst && !sel_docs.is_empty(), "Part A task {} unexpectedly abstained!", task.id);

            let mut order: Vec<usize> = if ccfg.target_only { vec![2] } else { vec![0, 1, 2] };
            for j in (1..order.len()).rev() { let k = (next_u64() as usize) % (j + 1); order.swap(j, k); }

            for &ai in &order {
                ink.switch(s_if).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                let t0 = Instant::now();
                ink.rewind_to_cs(if_sys_len, &if_sys_cs).unwrap();

                let mut mounted: Option<(&LiveZrk3Bank, Vec<usize>, Vec<f32>, Vec<f32>, ZrkPolicy, u32)> = None;
                if ai == 0 {
                    let (pages_raw, _, _) = expand_doc_pages_logpi(&sel_docs, &cp_lb_raw);
                    let mut ctx = String::from("Reference Notes:\n");
                    for &p in &pages_raw { ctx.push_str(&decode_toks_lossy(&ink.tk, bank_lb_raw.valid_tokens(p))); ctx.push('\n'); }
                    let rag_u = ink.encode(&format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question), true);
                    ink.prefill_stage(&rag_u, true, true).unwrap();
                } else {
                    let pol = if ai == 1 { old_policy } else { policy };
                    let smask = if ai == 1 { SLOT_MASK_ALL } else { ccfg.slot_mask };
                    let (zb, cp) = if ai == 2 { (bank_lb_fix, cp_lb_fix) } else { (&bank_lb_raw, &cp_lb_raw) };
                    let (pages, log_pis, pis) = expand_doc_pages_logpi(&sel_docs, cp);
                    let b_pre = pol.b_pre(if_sys_len + u_toks.len());
                    let vd = if ai == 2 { lb_v7_opt } else { None };
                    let _ = mount_q8_v7_prefill(&ink, zb, &pages, &log_pis, &pis, b_pre, smask, vd, use_learned_bias);
                    mounted = Some((zb, pages, log_pis, pis, pol, smask));
                    ink.prefill_stage(&u_toks, true, true).unwrap();
                }
                let pms = t0.elapsed().as_secs_f64() * 1e3;

                if let Some((zb, ref pages, ref log_pis, ref pis, pol, smask)) = mounted {
                    let vd = if ai == 2 { lb_v7_opt } else { None };
                    apply_decode_transition_v7(&ink, zb, pages, log_pis, pis, pol, smask, vd, use_learned_bias);
                }

                let t_d = Instant::now();
                let mut pos = ink.fed();
                let mut samp = Sampler::new(0.6, 40, 0.95, softcap, seed);
                let mut cur = samp.sample(&ink.eng.logits());
                let f_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let mut bytes = Vec::new();
                let mut n_gen = 0usize;
                let mut stopped = false;
                for _ in 0..IFEVAL_MAX_NEW {
                    n_gen += 1;
                    if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                    bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
                    ink.eng.set_tokens(pos, &[cur]);
                    wait_ok(&ink.eng.step(pos, true, false), "s4a_dec");
                    pos += 1;
                    cur = samp.sample(&ink.eng.logits());
                }
                let d_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let ans = String::from_utf8_lossy(&bytes).into_owned();
                let hit_cap = !stopped && n_gen >= IFEVAL_MAX_NEW;
                let ttft_ms = pms + f_ms;
                let e2e_ms = pms + d_ms;

                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.switch(home).unwrap();

                let (c_ok, f_ok, both_ok, _) = grade_ifeval_task(task, &ans);
                let echo = has_echo_artifact(&ans);
                let a = &mut pa_accs[ai];
                if c_ok { a.c_pass += 1; }
                if f_ok { a.f_pass += 1; }
                if both_ok { a.both_pass += 1; }
                if echo { a.echo += 1; }
                if hit_cap { a.hit_cap += 1; }
                a.both_vec.push(both_ok);
                a.c_vec.push(c_ok);
                a.gen_toks.push(n_gen as f64);
                a.ttft_ms.push(ttft_ms);
                a.e2e_ms.push(e2e_ms);
                let e = a.by_fam.entry(task.constraint.clone()).or_insert((0, 0, 0, 0));
                if c_ok { e.0 += 1; }
                if f_ok { e.1 += 1; }
                if both_ok { e.2 += 1; }
                e.3 += 1;

                writeln!(
                    tw,
                    "{{\"part\":\"A_mounted_ifeval\",\"id\":\"{}\",\"constraint\":\"{}\",\"arm\":\"{}\",\"constraint_pass\":{c_ok},\"fact_pass\":{f_ok},\"both_pass\":{both_ok},\"echo\":{echo},\"hit_cap\":{hit_cap},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft_ms:.2},\"e2e_ms\":{e2e_ms:.2},\"pred\":\"{}\"}}",
                    json_esc(&task.id), json_esc(&task.constraint), pa_arms[ai], json_esc(&ans)
                ).unwrap();
            }
        }

        // --- Part B (N=32): 4 arms (Base_NoMem, TextRAG_ForcedMount, ZRK3_Old_b2.5_ForcedMount, ZRK3_Fixed_ForcedMount) ---
        let pb_arms = ["Base_NoMem", "TextRAG_ForcedMount", "ZRK3_Old_b2.5_ForcedMount", "ZRK3_Fixed_ForcedMount"];
        #[derive(Default)]
        struct PbAcc {
            task_pass: usize, fmt_pass: usize, fmt_n: usize,
            contam: usize, echo: usize, hit_cap: usize,
            pass_vec: Vec<bool>, contam_vec: Vec<bool>,
            kls: Vec<f64>, gen_toks: Vec<f64>, ttft_ms: Vec<f64>, e2e_ms: Vec<f64>,
        }
        let mut pb_accs: Vec<PbAcc> = (0..4).map(|_| PbAcc::default()).collect();

        for (ti, task) in part_b.iter().enumerate() {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
            let seed = 900000 + (ti as u64) * 41;
            let force_docs: Vec<(u32, f32)> = task.force_mount_cids.iter().map(|&c| (c as u32, 1.0 / task.force_mount_cids.len().max(1) as f32)).collect();

            // Capture Base_NoMem first-token logits for exact KL
            let base_lg = {
                ink.switch(s_if).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.rewind_to_cs(if_sys_len, &if_sys_cs).unwrap();
                ink.prefill_stage(&u_toks, true, true).unwrap();
                let lg = ink.eng.logits().to_vec();
                ink.switch(home).unwrap();
                lg
            };

            let mut order: Vec<usize> = if ccfg.target_only { vec![3] } else { vec![0, 1, 2, 3] };
            for j in (1..order.len()).rev() { let k = (next_u64() as usize) % (j + 1); order.swap(j, k); }

            for &ai in &order {
                ink.switch(s_if).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                let t0 = Instant::now();
                ink.rewind_to_cs(if_sys_len, &if_sys_cs).unwrap();

                let mut mounted: Option<(&LiveZrk3Bank, Vec<usize>, Vec<f32>, Vec<f32>, ZrkPolicy, u32)> = None;
                match ai {
                    0 => {
                        ink.prefill_stage(&u_toks, true, true).unwrap();
                    }
                    1 => {
                        let (pages_raw, _, _) = expand_doc_pages_logpi(&force_docs, &cp_lb_raw);
                        let mut ctx = String::from("Reference Notes:\n");
                        for &p in &pages_raw { ctx.push_str(&decode_toks_lossy(&ink.tk, bank_lb_raw.valid_tokens(p))); ctx.push('\n'); }
                        let rag_u = ink.encode(&format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question), true);
                        ink.prefill_stage(&rag_u, true, true).unwrap();
                    }
                    2 | 3 => {
                        let pol = if ai == 2 { old_policy } else { policy };
                        let smask = if ai == 2 { SLOT_MASK_ALL } else { ccfg.slot_mask };
                        let (zb, cp) = if ai == 3 { (bank_lb_fix, cp_lb_fix) } else { (&bank_lb_raw, &cp_lb_raw) };
                        let (pages, log_pis, pis) = expand_doc_pages_logpi(&force_docs, cp);
                        let b_pre = pol.b_pre(if_sys_len + u_toks.len());
                        let vd = if ai == 3 { lb_v7_opt } else { None };
                        let _ = mount_q8_v7_prefill(&ink, zb, &pages, &log_pis, &pis, b_pre, smask, vd, use_learned_bias);
                        mounted = Some((zb, pages, log_pis, pis, pol, smask));
                        ink.prefill_stage(&u_toks, true, true).unwrap();
                    }
                    _ => unreachable!(),
                }
                let pms = t0.elapsed().as_secs_f64() * 1e3;

                if let Some((zb, ref pages, ref log_pis, ref pis, pol, smask)) = mounted {
                    let vd = if ai == 3 { lb_v7_opt } else { None };
                    apply_decode_transition_v7(&ink, zb, pages, log_pis, pis, pol, smask, vd, use_learned_bias);
                }

                let t_d = Instant::now();
                let lg0 = ink.eng.logits().to_vec();
                let mut pos = ink.fed();
                let mut samp = Sampler::new(0.6, 40, 0.95, softcap, seed);
                let mut cur = samp.sample(&lg0);
                let f_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let mut bytes = Vec::new();
                let mut n_gen = 0usize;
                let mut stopped = false;
                for _ in 0..IFEVAL_MAX_NEW {
                    n_gen += 1;
                    if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                    bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
                    ink.eng.set_tokens(pos, &[cur]);
                    wait_ok(&ink.eng.step(pos, true, false), "s4b_dec");
                    pos += 1;
                    cur = samp.sample(&ink.eng.logits());
                }
                let d_ms = t_d.elapsed().as_secs_f64() * 1e3;
                let kl = if ai == 0 { 0.0 } else { kl_div_logits(&base_lg, &lg0, softcap) };
                let ans = String::from_utf8_lossy(&bytes).into_owned();
                let hit_cap = !stopped && n_gen >= IFEVAL_MAX_NEW;
                let ttft_ms = pms + f_ms;
                let e2e_ms = pms + d_ms;

                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                ink.switch(home).unwrap();

                let (c_ok, _f_ok, both_ok, contam) = grade_ifeval_task(task, &ans);
                let echo = has_echo_artifact(&ans);
                let a = &mut pb_accs[ai];
                if both_ok { a.task_pass += 1; }
                if task.constraint != "none" { a.fmt_n += 1; if c_ok { a.fmt_pass += 1; } }
                if contam { a.contam += 1; }
                if echo { a.echo += 1; }
                if hit_cap { a.hit_cap += 1; }
                a.pass_vec.push(both_ok);
                a.contam_vec.push(contam);
                a.kls.push(kl);
                a.gen_toks.push(n_gen as f64);
                a.ttft_ms.push(ttft_ms);
                a.e2e_ms.push(e2e_ms);

                writeln!(
                    tw,
                    "{{\"part\":\"B_borderline_contam\",\"id\":\"{}\",\"constraint\":\"{}\",\"arm\":\"{}\",\"task_pass\":{both_ok},\"fmt_pass\":{c_ok},\"contam_leak\":{contam},\"echo\":{echo},\"hit_cap\":{hit_cap},\"kl\":{kl:.6},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft_ms:.2},\"e2e_ms\":{e2e_ms:.2},\"pred\":\"{}\"}}",
                    json_esc(&task.id), json_esc(&task.constraint), pb_arms[ai], json_esc(&ans)
                ).unwrap();
            }
        }
        tw.flush().unwrap();
        ink.drop_session(s_if).unwrap();

        let (mc_pa_bo_10, mc_pa_bo_01, mc_pa_bo_p) = mcnemar_exact_p(&pa_accs[2].both_vec, &pa_accs[1].both_vec);
        let (mc_pa_rag_10, mc_pa_rag_01, mc_pa_rag_p) = mcnemar_exact_p(&pa_accs[2].both_vec, &pa_accs[0].both_vec);
        let (mc_pb_pass_10, mc_pb_pass_01, mc_pb_pass_p) = mcnemar_exact_p(&pb_accs[3].pass_vec, &pb_accs[2].pass_vec);
        let (mc_pb_c_10, mc_pb_c_01, mc_pb_c_p) = mcnemar_exact_p(&pb_accs[2].contam_vec, &pb_accs[3].contam_vec);

        eprintln!("\n=== SUITE 4A: MOUNTED-PAGE IFEVAL (N=32, 8 constraint families, {:.1}s) ===", t_s4.elapsed().as_secs_f64());
        let mut pa_js = Vec::new();
        for (ai, name) in pa_arms.iter().enumerate() {
            let a = &pa_accs[ai];
            let (wb_lo, wb_hi) = wilson_ci_95(a.both_pass, 32);
            let mut fams: Vec<(&String, &(usize, usize, usize, usize))> = a.by_fam.iter().collect();
            fams.sort_by(|x, y| x.0.cmp(y.0));
            let fam_s = fams.iter().map(|(k, v)| format!("\"{k}\":{{\"c\":{},\"f\":{},\"both\":{},\"n\":{}}}", v.0, v.1, v.2, v.3)).collect::<Vec<_>>().join(", ");
            eprintln!(
                "  {:<22} | Constraint={:2}/32 Fact={:2}/32 BOTH={:2}/32 ({:.1}% [{:.3},{:.3}]) | Echo={:2}/32 Cap={:2}/32 | Tok={:5.1} TTFT={:6.1}ms E2E={:7.1}ms",
                name, a.c_pass, a.f_pass, a.both_pass, 100.0 * a.both_pass as f64 / 32.0, wb_lo, wb_hi, a.echo, a.hit_cap, mean(&a.gen_toks), mean(&a.ttft_ms), mean(&a.e2e_ms)
            );
            pa_js.push(format!(
                "        \"{name}\": {{\"constraint_pass\": {}, \"fact_pass\": {}, \"both_pass\": {}, \"both_wilson95\": [{wb_lo:.4}, {wb_hi:.4}], \"echo\": {}, \"hit_cap\": {}, \"mean_gen_toks\": {:.2}, \"ttft_ms\": {:.2}, \"e2e_ms\": {:.2}, \"by_family\": {{{fam_s}}}}}",
                a.c_pass, a.f_pass, a.both_pass, a.echo, a.hit_cap, mean(&a.gen_toks), mean(&a.ttft_ms), mean(&a.e2e_ms)
            ));
        }
        eprintln!("\n=== SUITE 4B: BORDERLINE FORCED-MOUNT CONTAMINATION (N=32, K=2 irrelevant mounted) ===");
        let mut pb_js = Vec::new();
        for (ai, name) in pb_arms.iter().enumerate() {
            let a = &pb_accs[ai];
            let (wp_lo, wp_hi) = wilson_ci_95(a.task_pass, 32);
            eprintln!(
                "  {:<28} | TaskPass={:2}/32 ({:.1}% [{:.3},{:.3}]) Fmt8={:2}/{} | Contam={:2}/32 Echo={:2}/32 Cap={:2}/32 | KL={:.5} (p95={:.5}) | Tok={:5.1} E2E={:7.1}ms",
                name, a.task_pass, 100.0 * a.task_pass as f64 / 32.0, wp_lo, wp_hi, a.fmt_pass, a.fmt_n, a.contam, a.echo, a.hit_cap,
                mean(&a.kls), pct(&a.kls, 0.95), mean(&a.gen_toks), mean(&a.e2e_ms)
            );
            pb_js.push(format!(
                "        \"{name}\": {{\"task_pass\": {}, \"task_wilson95\": [{wp_lo:.4}, {wp_hi:.4}], \"fmt_pass\": {}, \"fmt_n\": {}, \"contam_leak\": {}, \"echo\": {}, \"hit_cap\": {}, \"first_tok_kl_mean\": {:.6}, \"first_tok_kl_p95\": {:.6}, \"mean_gen_toks\": {:.2}, \"ttft_ms\": {:.2}, \"e2e_ms\": {:.2}}}",
                a.task_pass, a.fmt_pass, a.fmt_n, a.contam, a.echo, a.hit_cap, mean(&a.kls), pct(&a.kls, 0.95),
                mean(&a.gen_toks), mean(&a.ttft_ms), mean(&a.e2e_ms)
            ));
        }

        format!(
            "{{\n    \"elapsed_s\": {:.1},\n    \"part_a_mounted_ifeval\": {{\n      \"mcnemar_both\": {{\"fixed_vs_old_b25\": {{\"n10\": {mc_pa_bo_10}, \"n01\": {mc_pa_bo_01}, \"p_exact\": {mc_pa_bo_p:.6}}}, \"fixed_vs_textrag\": {{\"n10\": {mc_pa_rag_10}, \"n01\": {mc_pa_rag_01}, \"p_exact\": {mc_pa_rag_p:.6}}}}},\n      \"arms\": {{\n{}\n      }}\n    }},\n    \"part_b_borderline_contam\": {{\n      \"mcnemar\": {{\"task_pass_fixed_vs_old_b25\": {{\"n10\": {mc_pb_pass_10}, \"n01\": {mc_pb_pass_01}, \"p_exact\": {mc_pb_pass_p:.6}}}, \"contam_old_b25_vs_fixed\": {{\"n10\": {mc_pb_c_10}, \"n01\": {mc_pb_c_01}, \"p_exact\": {mc_pb_c_p:.6}}}}},\n      \"arms\": {{\n{}\n      }}\n    }}\n  }}",
            t_s4.elapsed().as_secs_f64(),
            pa_js.join(",\n"),
            pb_js.join(",\n")
        )
    } else { String::from("null") };

    let lb_stats_j = lb_byte_stats.to_json();
    let m5b_stats_j = m5b_byte_stats_opt.as_ref().map(|s| s.to_json()).unwrap_or_else(|| String::from("null"));
    let receipt = format!(
        "{{\n  \"experiment\": \"DOC319_LoopSynapse_v6_Step0_SpanCarve_Baseline\",\n  \"policy\": \"{}\",\n  \"compress_spec\": \"{compress_spec}\",\n  \"slot_mask\": \"{}\",\n  \"quant\": \"{:?}\",\n  \"no_src_hdr\": {},\n  \"target_only\": {},\n  \"lb_byte_stats\": {lb_stats_j},\n  \"hm5b_byte_stats\": {m5b_stats_j},\n  \"tag\": \"{tag}\",\n  \"cost_usd\": 0.0,\n  \"total_elapsed_s\": {:.1},\n  \"suite1_livingbench\": {suite1_json},\n  \"suite2_hm5b_warm_f1\": {suite2_json},\n  \"suite3_d3_long_context\": {suite3_json},\n  \"suite4_mounted_ifeval_and_contam\": {suite4_json}\n}}\n",
        policy.name, ccfg.slot_mask_name, ccfg.quant, ccfg.no_src_hdr, ccfg.target_only,
        t_global.elapsed().as_secs_f64()
    );
    let rpath = out_dir.join(format!("step0_{tag}_receipt.json"));
    fs::write(&rpath, &receipt).unwrap();
    eprintln!("\n[H-M6g Stage 2 COMPLETE] Saved receipt -> {} (total {:.1}s)", rpath.display(), t_global.elapsed().as_secs_f64());
}
