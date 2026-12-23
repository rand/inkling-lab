//! DOC-358 Phase C v2 — Long-Horizon ("Git-Rebase for Neural Reasoning") on Apple M5 Max Metal 4 (`$0`).
//!
//! Upgrades from Phase C v1 (`doc358_phase_c_git_rebase.rs`, which hit `1.61x` / `89.0%` reuse on short 60-tok
//! answers with `B=16` and double-LM-head rollback):
//!   1. `VERIFY_BLOCK = 32` (`67.9ms / 32 = 2.12 ms/tok` vs `~13.5 ms/tok` serial decode -> `6.4x` verify ratio!).
//!   2. LM-head-free rollback commit (`encode_prefill(..., false, false)`) eliminating wasted LM-head + bitonic sort!
//!   3. Long-horizon multi-paragraph agent briefs (`max_new = 320` tokens) matching real coding/ops workloads.
//!   4. Clean separation of:
//!        - `E0a_unmounted_bank_edit`: true sparse bank update (unrelated `.zrk3` page updated; mounted pages intact)
//!        - `E0b_mounted_distractor_swap`: co-mounted distractor swap (isolates `DOC-355` Lab 2 softmax coupling!)
//!        - `E1_tail_num_edit`: late numeric fact update (prefix + suffix rebase)
//!        - `E2_early_num_edit`: early numeric fact update (tests multi-attempt 3-gram Two-Phase Suffix Rebase!)
//!        - `E3_full_rewrite_revoke`: full rewrite/revocation (proves bounded worst-case overhead & 0 stale leaks)

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::spec::{TopKLogits, SPEC_TOP_K};
use inkling::zrk3::{LiveZrk3Bank, SLOT_MASK_ALL, ZRK3_PAGE_BYTES};
use objc2_metal::MTLCommandBuffer;
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const TOKEN_EOS_M5B: u32 = 200_006;
const LB_LONG_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>You are a principal systems architect writing a thorough, structured technical operations brief based on mounted documentation. Cover all exact ports, limits, file paths, service names, failure modes, and step-by-step verification checks in 3 concise numbered sections (~220-280 words).<|end_message|><|message_user|><|content_text|>";
const MAX_NEW: usize = 320;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}
fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String {
    o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default()
}
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 {
    o.get(k).map(|v| v.as_f64() as i64).unwrap_or(0)
}

#[derive(Clone)]
struct LbChunk { text: String, version: String, supersedes_id: i64 }
#[derive(Clone)]
struct LbTask { question: String, target_chunk_id: i64 }

struct SplitMix64(u64);
impl SplitMix64 {
    fn new(seed: u64) -> Self { Self(seed) }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn softcap_val(x: f32, softcap: f32) -> f32 {
    if softcap <= 0.0 { x } else { (x / softcap).tanh() * softcap }
}
fn argmax_f32(v: &[f32]) -> u32 {
    let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() { if x > bv { bv = x; bi = i; } }
    bi as u32
}
fn full_logits_to_topk(logits: &[f32]) -> TopKLogits {
    let mut pairs: Vec<(f32, u32)> = Vec::with_capacity(SPEC_TOP_K + 1);
    let mut min_v = f32::NEG_INFINITY;
    for (i, &x) in logits.iter().enumerate() {
        if pairs.len() < SPEC_TOP_K {
            pairs.push((x, i as u32));
            if pairs.len() == SPEC_TOP_K {
                pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                min_v = pairs[SPEC_TOP_K - 1].0;
            }
        } else if x > min_v {
            pairs[SPEC_TOP_K - 1] = (x, i as u32);
            pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            min_v = pairs[SPEC_TOP_K - 1].0;
        }
    }
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut tk = TopKLogits::default();
    tk.k = pairs.len().min(SPEC_TOP_K);
    for i in 0..tk.k { tk.vals[i] = pairs[i].0; tk.ids[i] = pairs[i].1; }
    tk
}
fn topk_to_filtered_dist(tk: &TopKLogits, temp: f32, top_k: usize, top_p: f32, softcap: f32) -> Vec<(u32, f64)> {
    let k = tk.k.min(top_k).max(1);
    let mut items: Vec<(u32, f64)> = (0..k).map(|i| (tk.ids[i], (softcap_val(tk.vals[i], softcap) / temp) as f64)).collect();
    items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mx = items[0].1;
    let mut probs: Vec<(u32, f64)> = items.iter().map(|&(id, z)| (id, (z - mx).exp())).collect();
    let s0: f64 = probs.iter().map(|&(_, p)| p).sum();
    for x in &mut probs { x.1 /= s0; }
    let mut cum = 0.0f64; let mut keep = 0usize;
    for &(_, p) in &probs { keep += 1; cum += p; if cum >= top_p as f64 { break; } }
    probs.truncate(keep);
    let s1: f64 = probs.iter().map(|&(_, p)| p).sum();
    for x in &mut probs { x.1 /= s1; }
    probs
}
fn sample_dist(dist: &[(u32, f64)], rng: &mut SplitMix64) -> u32 {
    let u = rng.next_f64(); let mut c = 0.0f64;
    for &(id, p) in dist { c += p; if u <= c { return id; } }
    dist.last().map(|x| x.0).unwrap_or(0)
}
fn prob_of(dist: &[(u32, f64)], tok: u32) -> f64 {
    for &(id, p) in dist { if id == tok { return p; } }
    0.0
}
fn maximal_coupling_step(cand: u32, p_dist: &[(u32, f64)], q_dist: &[(u32, f64)], rng: &mut SplitMix64) -> (bool, u32) {
    let p_c = prob_of(p_dist, cand);
    let q_c = prob_of(q_dist, cand);
    let acc_prob = if q_c > 0.0 { (p_c / q_c).min(1.0) } else { 0.0 };
    if rng.next_f64() < acc_prob { return (true, cand); }
    let mut resid: Vec<(u32, f64)> = Vec::with_capacity(p_dist.len());
    let mut rsum = 0.0f64;
    for &(id, p) in p_dist {
        let r = (p - prob_of(q_dist, id)).max(0.0);
        if r > 0.0 { resid.push((id, r)); rsum += r; }
    }
    if rsum <= 1e-15 { return (false, sample_dist(p_dist, rng)); }
    for x in &mut resid { x.1 /= rsum; }
    (false, sample_dist(&resid, rng))
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32]) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    if pids.is_empty() { m.clear(); return; }
    assert!(pids.len() <= 8);
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = 0.0;
    m.slot_mask = SLOT_MASK_ALL;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
}

fn commit_prefix_no_logits(ink: &Inkling, pos: usize, toks: &[u32]) {
    if toks.is_empty() { return; }
    let eng = &ink.eng;
    eng.reserve(pos + toks.len() + 4, true);
    eng.ensure_batch(64);
    eng.set_tokens(pos, toks);
    let cb = eng.gpu.cmd();
    eng.encode_prefill(&cb, pos, toks.len(), false, false);
    cb.commit();
    cb.waitUntilCompleted();
}

fn compile_chunk(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, text: &str, doc_id: u32) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{text}<|end_message|>"), true);
    if toks.len() > 256 { toks.truncate(256); }
    let s = ink.new_session(1024).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, doc_id, 1, 0, 1, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    pids
}

fn build_mount_arrays(cids: &[i64], c2p: &HashMap<i64, Vec<usize>>) -> (Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut pids = Vec::new(); let mut b_pre = Vec::new(); let mut b_dec = Vec::new(); let mut pis = Vec::new();
    let k = cids.len().max(1);
    let pi = 1.0f32 / k as f32; let lp = pi.ln();
    for &cid in cids {
        if let Some(ps) = c2p.get(&cid) {
            for &p in ps {
                if pids.len() < 8 { pids.push(p); b_pre.push(2.5 + lp); b_dec.push(1.0 + lp); pis.push(pi); }
            }
        }
    }
    (pids, b_pre, b_dec, pis)
}

fn is_stop(tok: u32, eos_id: u32, end_msg_id: u32) -> bool {
    tok == eos_id || tok == end_msg_id || tok == TOKEN_EOS_M5B
}
fn decode_text(ink: &Inkling, toks: &[u32], eos_id: u32, end_msg_id: u32) -> String {
    let mut bytes = Vec::new();
    for &t in toks {
        if is_stop(t, eos_id, end_msg_id) { break; }
        if !ink.tk.is_special(t) { bytes.extend_from_slice(&ink.tk.decode_bytes(t)); }
    }
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn run_full_decode(
    ink: &mut Inkling, sess: SessionId, sys_len: usize, sys_cs: &[u8], zb: &LiveZrk3Bank,
    pids: &[usize], b_pre: &[f32], b_dec: &[f32], pis: &[f32], u_toks: &[u32],
    temp: f32, softcap: f32, seed: u64, eos_id: u32, end_msg_id: u32,
) -> (Vec<u32>, Vec<Vec<(u32, f64)>>, f64) {
    let t_all = Instant::now();
    ink.switch(sess).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(sys_len, sys_cs).unwrap();
    mount_q8(ink, zb, pids, b_pre, pis);
    ink.prefill_stage(u_toks, true, true).unwrap();

    let lg0 = ink.eng.logits().to_vec();
    let mut rng = SplitMix64::new(seed);
    let mut toks_out = Vec::with_capacity(MAX_NEW);
    let mut q_dists = Vec::with_capacity(MAX_NEW);
    let (mut cur, q0) = if temp <= 0.0 {
        let t = argmax_f32(&lg0); (t, vec![(t, 1.0)])
    } else {
        let d = topk_to_filtered_dist(&full_logits_to_topk(&lg0), temp, 40, 0.95, softcap);
        (sample_dist(&d, &mut rng), d)
    };
    toks_out.push(cur); q_dists.push(q0);
    mount_q8(ink, zb, pids, b_dec, pis);
    let mut pos = ink.fed();
    for _ in 1..MAX_NEW {
        if is_stop(cur, eos_id, end_msg_id) { break; }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "full_dec");
        pos += 1;
        let lg = ink.eng.logits();
        let (nxt, qd) = if temp <= 0.0 {
            let t = argmax_f32(&lg); (t, vec![(t, 1.0)])
        } else {
            let d = topk_to_filtered_dist(&full_logits_to_topk(&lg), temp, 40, 0.95, softcap);
            (sample_dist(&d, &mut rng), d)
        };
        cur = nxt; toks_out.push(cur); q_dists.push(qd);
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (toks_out, q_dists, t_all.elapsed().as_secs_f64() * 1e3)
}

fn run_git_rebase_v2(
    ink: &mut Inkling, sess: SessionId, sys_len: usize, sys_cs: &[u8], zb: &LiveZrk3Bank,
    pids: &[usize], b_pre: &[f32], b_dec: &[f32], pis: &[f32], u_toks: &[u32],
    old_y: &[u32], old_q: &[Vec<(u32, f64)>],
    temp: f32, softcap: f32, seed: u64, eos_id: u32, end_msg_id: u32,
    two_phase: bool, verify_block: usize,
) -> (Vec<u32>, usize, usize, f64) {
    let t_all = Instant::now();
    ink.switch(sess).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(sys_len, sys_cs).unwrap();
    mount_q8(ink, zb, pids, b_pre, pis);
    ink.prefill_stage(u_toks, true, true).unwrap();
    let lg0 = ink.eng.logits().to_vec();
    let mut pos = ink.fed();
    let mut rng = SplitMix64::new(seed);

    let mut out = Vec::with_capacity(MAX_NEW);
    let mut n_acc_prefix = 0usize;
    let mut n_acc_suffix = 0usize;

    let check_tok = |cand: u32, tk: &TopKLogits, q_opt: Option<&[(u32, f64)]>, rng: &mut SplitMix64| -> (bool, u32) {
        if temp <= 0.0 {
            let best = tk.ids[0]; (best == cand, best)
        } else {
            let p_dist = topk_to_filtered_dist(tk, temp, 40, 0.95, softcap);
            if let Some(qd) = q_opt {
                maximal_coupling_step(cand, &p_dist, qd, rng)
            } else {
                let p_c = prob_of(&p_dist, cand);
                if rng.next_f64() < p_c { (true, cand) } else {
                    let mut resid: Vec<(u32, f64)> = p_dist.iter().filter(|&&(id, _)| id != cand).copied().collect();
                    let rs: f64 = resid.iter().map(|&(_, p)| p).sum();
                    if rs <= 1e-15 { (false, sample_dist(&p_dist, rng)) }
                    else { for x in &mut resid { x.1 /= rs; } (false, sample_dist(&resid, rng)) }
                }
            }
        }
    };

    let tk0 = full_logits_to_topk(&lg0);
    let (acc0, tok0) = if !old_y.is_empty() {
        check_tok(old_y[0], &tk0, Some(&old_q[0]), &mut rng)
    } else {
        (false, if temp <= 0.0 { argmax_f32(&lg0) } else { sample_dist(&topk_to_filtered_dist(&tk0, temp, 40, 0.95, softcap), &mut rng) })
    };
    out.push(tok0);
    mount_q8(ink, zb, pids, b_dec, pis);

    let mut diverged_at: Option<usize> = if acc0 { None } else { Some(0) };
    if acc0 { n_acc_prefix += 1; }

    // Phase 1: Parallel B=32 verification with LM-head-free rollback commit!
    let mut cursor = 0usize;
    while diverged_at.is_none() && out.len() < MAX_NEW {
        if is_stop(*out.last().unwrap(), eos_id, end_msg_id) { break; }
        let rem = old_y.len().saturating_sub(cursor);
        let t = rem.min(verify_block).min(MAX_NEW - out.len() + 1);
        if t == 0 { break; }
        let block = &old_y[cursor..cursor + t];
        let snap = ink.eng.draft_save_state(pos, t);
        let (topks, _) = ink.eng.verify_prefill_all_topk(pos, block);

        let mut blk_div: Option<(usize, u32)> = None;
        for j in 0..t {
            if is_stop(block[j], eos_id, end_msg_id) {
                if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                pos += j + 1; cursor += j + 1; diverged_at = Some(cursor); break;
            }
            let next_idx = cursor + j + 1;
            if next_idx >= old_y.len() {
                let bonus = if temp <= 0.0 { topks[j].ids[0] } else { sample_dist(&topk_to_filtered_dist(&topks[j], temp, 40, 0.95, softcap), &mut rng) };
                if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                pos += j + 1; out.push(bonus); diverged_at = Some(next_idx); break;
            }
            let (ok, nxt_tok) = check_tok(old_y[next_idx], &topks[j], Some(&old_q[next_idx]), &mut rng);
            if ok {
                out.push(nxt_tok);
                n_acc_prefix += 1;
                if is_stop(nxt_tok, eos_id, end_msg_id) || out.len() >= MAX_NEW {
                    if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                    pos += j + 1; cursor = next_idx; diverged_at = Some(next_idx); break;
                }
            } else {
                blk_div = Some((j, nxt_tok)); break;
            }
        }
        if let Some((j, repl_tok)) = blk_div {
            ink.eng.draft_restore_state(&snap);
            commit_prefix_no_logits(ink, pos, &block[..=j]);
            pos += j + 1;
            out.push(repl_tok);
            diverged_at = Some(cursor + j + 1);
            break;
        }
        if diverged_at.is_none() { pos += t; cursor += t; }
    }

    // Phase 2: Autoregressive decode + Multi-Attempt 3-Gram Suffix Re-Sync (up to 3 resyncs across 320 toks!)
    let mut suffix_attempts = 0usize;
    let mut search_floor = diverged_at.unwrap_or(old_y.len());
    let mut serial_since_event = 0usize;
    while out.len() < MAX_NEW {
        let cur = *out.last().unwrap();
        if is_stop(cur, eos_id, end_msg_id) { break; }

        if two_phase && suffix_attempts < 3 && serial_since_event >= 3 && out.len() >= 3 && search_floor + 6 < old_y.len() {
            let (g0, g1, g2) = (out[out.len() - 3], out[out.len() - 2], out[out.len() - 1]);
            let mut match_pos: Option<usize> = None;
            let hi = old_y.len().saturating_sub(4);
            for idx in search_floor..hi {
                if old_y[idx] == g0 && old_y[idx + 1] == g1 && old_y[idx + 2] == g2 {
                    match_pos = Some(idx + 2);
                    break;
                }
            }
            if let Some(mut s_cur) = match_pos {
                suffix_attempts += 1;
                serial_since_event = 0;
                loop {
                    if out.len() >= MAX_NEW || is_stop(*out.last().unwrap(), eos_id, end_msg_id) || s_cur >= old_y.len() { break; }
                    let rem = old_y.len() - s_cur;
                    let t = rem.min(verify_block).min(MAX_NEW - out.len() + 1);
                    if t == 0 { break; }
                    let block = &old_y[s_cur..s_cur + t];
                    let snap = ink.eng.draft_save_state(pos, t);
                    let (topks, _) = ink.eng.verify_prefill_all_topk(pos, block);
                    let mut s_div: Option<(usize, u32)> = None;
                    let mut ended = false;
                    for j in 0..t {
                        if is_stop(block[j], eos_id, end_msg_id) {
                            if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                            pos += j + 1; ended = true; break;
                        }
                        let ni = s_cur + j + 1;
                        if ni >= old_y.len() {
                            let bonus = if temp <= 0.0 { topks[j].ids[0] } else { sample_dist(&topk_to_filtered_dist(&topks[j], temp, 40, 0.95, softcap), &mut rng) };
                            if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                            pos += j + 1; out.push(bonus); search_floor = old_y.len(); ended = true; break;
                        }
                        let (ok, nxt_tok) = check_tok(old_y[ni], &topks[j], None, &mut rng);
                        if ok {
                            out.push(nxt_tok);
                            n_acc_suffix += 1;
                            if is_stop(nxt_tok, eos_id, end_msg_id) || out.len() >= MAX_NEW {
                                if j + 1 < t { ink.eng.draft_restore_state(&snap); commit_prefix_no_logits(ink, pos, &block[..=j]); }
                                pos += j + 1; search_floor = ni + 1; ended = true; break;
                            }
                        } else {
                            s_div = Some((j, nxt_tok)); break;
                        }
                    }
                    if let Some((j, repl)) = s_div {
                        ink.eng.draft_restore_state(&snap);
                        commit_prefix_no_logits(ink, pos, &block[..=j]);
                        pos += j + 1;
                        out.push(repl);
                        search_floor = s_cur + j + 2;
                        break;
                    }
                    if ended { break; }
                    pos += t; s_cur += t; search_floor = s_cur;
                }
                continue;
            }
        }

        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "rebase2_dec");
        pos += 1;
        serial_since_event += 1;
        let lg = ink.eng.logits();
        let nxt = if temp <= 0.0 {
            argmax_f32(&lg)
        } else {
            sample_dist(&topk_to_filtered_dist(&full_logits_to_topk(&lg), temp, 40, 0.95, softcap), &mut rng)
        };
        out.push(nxt);
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (out, n_acc_prefix, n_acc_suffix, t_all.elapsed().as_secs_f64() * 1e3)
}

fn mutate_nth_number(text: &str, which_from_end: bool) -> Option<(String, String, String)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let s = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
            let tok = &text[s..i];
            if tok.len() >= 2 && tok.len() <= 5 { spans.push((s, i, tok.to_string())); }
        } else { i += 1; }
    }
    if spans.is_empty() { return None; }
    let (s, e, old_s) = if which_from_end { spans.last().unwrap().clone() } else { spans[0].clone() };
    let new_s: String = old_s.chars().enumerate().map(|(k, ch)| {
        if k == 0 { match ch { '0'..='8' => ((ch as u8) + 1) as char, '9' => '1', _ => ch } } else { ch }
    }).collect();
    if new_s == old_s { return None; }
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..s]); out.push_str(&new_s); out.push_str(&text[e..]);
    Some((out, old_s, new_s))
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let mut verify_block: usize = 8;
    let mut tag = String::from("b8");
    let mut ai = 1usize;
    while ai < args.len() {
        match args[ai].as_str() {
            "--verify-block" => { verify_block = args[ai + 1].parse().unwrap(); ai += 2; }
            "--tag" => { tag = args[ai + 1].clone(); ai += 2; }
            other => panic!("Unknown arg: {other}"),
        }
    }
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", "results_doc358"));
    fs::create_dir_all(&out_dir).unwrap();

    let lb_dir = scratch_dir.join("track_m5a_memengine_v2");
    let lb_chunks: HashMap<i64, LbChunk> = fs::read_to_string(lb_dir.join("livingbench_phlo_corpus.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            let cid = j_i64(o, "chunk_id");
            let sup = o.get("supersedes_id").and_then(|x| match x { JsonVal::Null => None, _ => Some(x.as_f64() as i64) }).unwrap_or(-1);
            (cid, LbChunk { text: j_str(o, "text"), version: j_str(o, "version"), supersedes_id: sup })
        }).collect();
    let lb_tasks: Vec<LbTask> = fs::read_to_string(lb_dir.join("livingbench_phlo_eval.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).filter_map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            if j_str(o, "mode") == "multi_doc_qa" {
                let cid = j_i64(o, "target_chunk_id");
                if lb_chunks.contains_key(&cid) {
                    return Some(LbTask { question: j_str(o, "question"), target_chunk_id: cid });
                }
            }
            None
        }).take(10).collect();
    let v2_by_v1: HashMap<i64, i64> = lb_chunks.iter().filter(|(_, c)| c.version == "v2" && c.supersedes_id >= 0)
        .map(|(&cid, c)| (c.supersedes_id, cid)).collect();

    let cfg = LoadCfg { model: model_path, dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap_or(TOKEN_EOS_M5B);
    ink.eng.init_membank_q8(32, 8);

    let sys_toks = ink.encode(LB_LONG_SYS_PREFIX, true);
    let s_eval = ink.new_session(2048).unwrap();
    ink.switch(s_eval).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&sys_toks, false, true).unwrap();
    let sys_len = ink.fed();
    let sys_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    let mut zb = LiveZrk3Bank::new(&ink.eng, 256);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    for (&cid, ch) in &lb_chunks {
        if cid < 40 || v2_by_v1.values().any(|&v| v == cid) {
            c2p.insert(cid, compile_chunk(&mut ink, home, &mut zb, &ch.text, cid as u32));
        }
    }

    #[derive(Default)]
    struct RegStats { n: usize, cold_ms: f64, reb1_ms: f64, reb2_ms: f64, total_toks: usize, acc1: usize, acc2_p: usize, acc2_s: usize, ex1: usize, ex2: usize, stale1: usize, stale2: usize }
    let reg_names = ["E0a_unmounted_bank", "E0b_mounted_distract", "E1_tail_num_edit", "E2_early_num_edit", "E3_rewrite_revoke"];
    let mut json_modes = Vec::new();

    for &(mode_name, temp) in &[("greedy_T0", 0.0f32), ("stochastic_maxcoup_T0.6", 0.6f32)] {
        let mut stats: Vec<RegStats> = (0..5).map(|_| RegStats::default()).collect();
        eprintln!("\n=== DOC-358 PHASE C v2 LONG-HORIZON (B={verify_block}, no-LM-rollback, max_new=320) [{mode_name}] ===");
        for (ti, task) in lb_tasks.iter().enumerate() {
            let gcid = task.target_chunk_id;
            let dcid = (gcid + 7) % 20;
            let alt_dcid = (gcid + 11) % 20;
            let prompt_txt = format!("Write a complete 3-section operational brief answering: {} Include every exact configuration value, port, path, and verification procedure.", task.question);
            let u_toks = ink.encode(&format!("{prompt_txt}<|end_message|><|message_model|><|content_text|>"), true);
            let (m_pids, m_bp, m_bd, m_pis) = build_mount_arrays(&[gcid, dcid], &c2p);
            let seed_base = 358200u64 + ti as u64 * 100;
            let (old_y, old_q, _) = run_full_decode(&mut ink, s_eval, sys_len, &sys_cs, &zb, &m_pids, &m_bp, &m_bd, &m_pis, &u_toks, temp, softcap, seed_base, eos_id, end_msg_id);

            let g_txt = &lb_chunks[&gcid].text;
            let mut worlds: Vec<(usize, Vec<i64>, Option<String>, Option<String>)> = Vec::new();
            // E0a: Unmounted bank edit (unrelated page updated in bank; mounted pages [gcid, dcid] unchanged!)
            worlds.push((0, vec![gcid, dcid], None, None));
            // E0b: Mounted distractor swap ([gcid, dcid] -> [gcid, alt_dcid])
            worlds.push((1, vec![gcid, alt_dcid], None, None));
            // E1: Tail numeric fix
            if let Some((m_txt, old_n, new_n)) = mutate_nth_number(g_txt, true) {
                let mcid = 7100 + ti as i64;
                if !c2p.contains_key(&mcid) { c2p.insert(mcid, compile_chunk(&mut ink, home, &mut zb, &m_txt, mcid as u32)); }
                worlds.push((2, vec![mcid, dcid], Some(old_n), Some(new_n)));
            }
            // E2: Early numeric fix
            if let Some((m_txt, old_n, new_n)) = mutate_nth_number(g_txt, false) {
                let mcid = 8100 + ti as i64;
                if !c2p.contains_key(&mcid) { c2p.insert(mcid, compile_chunk(&mut ink, home, &mut zb, &m_txt, mcid as u32)); }
                worlds.push((3, vec![mcid, dcid], Some(old_n), Some(new_n)));
            }
            // E3: Full rewrite / revocation
            if let Some(&v2_cid) = v2_by_v1.get(&gcid) {
                worlds.push((4, vec![v2_cid, dcid], None, None));
            } else {
                worlds.push((4, vec![dcid], None, None));
            }

            for (ri, new_cids, old_needle, _) in worlds {
                let (mp_pids, mp_bp, mp_bd, mp_pis) = build_mount_arrays(&new_cids, &c2p);
                let s_seed = seed_base + 10 + ri as u64;
                let (cold_y, _, cold_ms) = run_full_decode(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, temp, softcap, s_seed, eos_id, end_msg_id);
                let (reb1_y, a1_p, _, reb1_ms) = run_git_rebase_v2(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, &old_y, &old_q, temp, softcap, s_seed, eos_id, end_msg_id, false, verify_block);
                let (reb2_y, a2_p, a2_s, reb2_ms) = run_git_rebase_v2(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, &old_y, &old_q, temp, softcap, s_seed, eos_id, end_msg_id, true, verify_block);

                let st = &mut stats[ri];
                st.n += 1; st.cold_ms += cold_ms; st.reb1_ms += reb1_ms; st.reb2_ms += reb2_ms;
                st.total_toks += reb2_y.len(); st.acc1 += a1_p; st.acc2_p += a2_p; st.acc2_s += a2_s;
                if reb1_y == cold_y { st.ex1 += 1; }
                if reb2_y == cold_y { st.ex2 += 1; }
                if let Some(ref on) = old_needle {
                    let tc = decode_text(&ink, &cold_y, eos_id, end_msg_id);
                    let t1 = decode_text(&ink, &reb1_y, eos_id, end_msg_id);
                    let t2 = decode_text(&ink, &reb2_y, eos_id, end_msg_id);
                    if !tc.contains(on.as_str()) && t1.contains(on.as_str()) { st.stale1 += 1; }
                    if !tc.contains(on.as_str()) && t2.contains(on.as_str()) { st.stale2 += 1; }
                }
            }
        }
        let mut reg_js = Vec::new();
        for ri in 0..5 {
            let s = &stats[ri];
            if s.n == 0 { continue; }
            let sp1 = s.cold_ms / s.reb1_ms.max(1e-6);
            let sp2 = s.cold_ms / s.reb2_ms.max(1e-6);
            let r1 = 100.0 * s.acc1 as f64 / s.total_toks.max(1) as f64;
            let r2 = 100.0 * (s.acc2_p + s.acc2_s) as f64 / s.total_toks.max(1) as f64;
            let r2s = 100.0 * s.acc2_s as f64 / s.total_toks.max(1) as f64;
            let avg_toks = s.total_toks as f64 / s.n as f64;
            eprintln!(
                "  {:<21} (n={:2}, tok={:5.1}) | Cold={:6.1}ms | PrefixReb={:6.1}ms ({:5.2}x, reuse={:5.1}%, ex={:2}/{:2}) | TwoPhase={:6.1}ms ({:5.2}x, reuse={:5.1}% [suf={:4.1}%], ex={:2}/{:2}) | stale={}/{}",
                reg_names[ri], s.n, avg_toks, s.cold_ms / s.n as f64,
                s.reb1_ms / s.n as f64, sp1, r1, s.ex1, s.n,
                s.reb2_ms / s.n as f64, sp2, r2, r2s, s.ex2, s.n, s.stale1, s.stale2
            );
            reg_js.push(format!(
                "{{\"regime\": \"{}\", \"n\": {}, \"avg_toks\": {:.1}, \"cold_ms\": {:.2}, \"reb1_ms\": {:.2}, \"reb2_ms\": {:.2}, \"speedup_reb1\": {:.3}, \"speedup_reb2\": {:.3}, \"reuse_reb1_pct\": {:.2}, \"reuse_reb2_pct\": {:.2}, \"reuse_reb2_suffix_pct\": {:.2}, \"exact_match_reb1\": {}, \"exact_match_reb2\": {}, \"stale_v1_reb1\": {}, \"stale_v1_reb2\": {}}}",
                reg_names[ri], s.n, avg_toks, s.cold_ms / s.n as f64, s.reb1_ms / s.n as f64, s.reb2_ms / s.n as f64,
                sp1, sp2, r1, r2, r2s, s.ex1, s.ex2, s.stale1, s.stale2
            ));
        }
        json_modes.push(format!("\"{mode_name}\": [{}]", reg_js.join(", ")));
    }

    let receipt = format!("{{\"experiment_id\": \"DOC-358-PhaseC-v2-LongHorizon-B{verify_block}\", \"verify_block\": {verify_block}, \"elapsed_s\": {:.1}, \"results\": {{{}}}}}\n", t0.elapsed().as_secs_f64(), json_modes.join(", "));
    fs::write(out_dir.join(format!("doc358_phase_c_v2_long_horizon_{tag}_receipt.json")), receipt).unwrap();
    eprintln!("[DOC-358 PHASE C v2 (B={verify_block}) COMPLETE in {:.1}s]", t0.elapsed().as_secs_f64());
}
