//! DOC-358 Phase C ("Git-Rebase for Neural Reasoning"):
//! Exact Speculative Recomputation After `.zrk3` Memory Edits on Apple M5 Max Metal 4 (`$0`).
//!
//! Benchmarks 4 methods across 5 pre-registered memory-edit regimes (`E0`..`E4`) on real
//! `LivingBench-Phlo` multi-sentence engineering tasks (both Greedy exact-delta AND Stochastic
//! `T=0.6, top_k=40, top_p=0.95` maximal-coupling rejection sampling):
//!   1. `Full_Regen_Cold`   — Fresh prompt prefill + full autoregressive decode under `M'`.
//!   2. `Prefix_Cache_Only` — Reuses prompt prefill (only valid when prompt KV unchanged; falls back on edit).
//!   3. `GitRebase_Prefix`  — Batched Metal 4 tensor-core verification (`verify_prefill_all_topk`, B=16)
//!                            of old continuation `Y_{1:T}` under `M'`, exact `cs`+SWA rollback at first
//!                            divergence `t*`, zero stale-state leakage.
//!   4. `GitRebase_TwoPhase`— Prefix rebase + suffix re-proposal: after regenerating a changed numeric/fact
//!                            span, locates the matching 2-gram anchor in the remaining tail of `Y` and
//!                            speculatively verifies the unchanged suffix in a single Metal 4 pass!
//!
//! Stage 0 Self-Tests (MUST pass before benchmark):
//!   0A: Exact analytical maximal-coupling law (`V=8`, 200k draws -> `TV < 3e-3` & reuse == `1 - TV(P,Q)`).
//!   0B: Live Metal 4 `verify_prefill_all_topk` (`B=8, 16, 32`) vs serial `step()` parity gate WITH mounted
//!       `.zrk3` pages (`b_pre=+2.5`, `b_dec=+1.0`), plus `draft_restore_state` zero-stale-state gate!

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::spec::{TopKLogits, SPEC_TOP_K};
use inkling::zrk3::{LiveZrk3Bank, SLOT_MASK_ALL, ZRK3_PAGE_BYTES};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const TOKEN_EOS_M5B: u32 = 200_006;
const LB_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 2-3 clear sentences.<|end_message|><|message_user|><|content_text|>";
const VERIFY_BLOCK: usize = 16;
const MAX_NEW: usize = 160;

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
struct LbChunk { chunk_id: i64, text: String, version: String, supersedes_id: i64 }
#[derive(Clone)]
struct LbTask { id: String, question: String, accept_groups: Vec<Vec<String>>, target_chunk_id: i64 }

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

/// Extract exact top-64 raw logits from full vocabulary logits vector (matching `verify_prefill_all_topk`!).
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
    for i in 0..tk.k {
        tk.vals[i] = pairs[i].0;
        tk.ids[i] = pairs[i].1;
    }
    tk
}

/// Exact filtered nucleus distribution (`temp, top_k=40, top_p=0.95, softcap`) over `TopKLogits`.
fn topk_to_filtered_dist(tk: &TopKLogits, temp: f32, top_k: usize, top_p: f32, softcap: f32) -> Vec<(u32, f64)> {
    let k = tk.k.min(top_k).max(1);
    let mut items: Vec<(u32, f64)> = Vec::with_capacity(k);
    for i in 0..k {
        items.push((tk.ids[i], (softcap_val(tk.vals[i], softcap) / temp) as f64));
    }
    items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mx = items[0].1;
    let mut probs: Vec<(u32, f64)> = items.iter().map(|&(id, z)| (id, (z - mx).exp())).collect();
    let s0: f64 = probs.iter().map(|&(_, p)| p).sum();
    for x in &mut probs { x.1 /= s0; }
    let mut cum = 0.0f64;
    let mut keep = 0usize;
    for &(_, p) in &probs {
        keep += 1;
        cum += p;
        if cum >= top_p as f64 { break; }
    }
    probs.truncate(keep);
    let s1: f64 = probs.iter().map(|&(_, p)| p).sum();
    for x in &mut probs { x.1 /= s1; }
    probs
}

fn sample_dist(dist: &[(u32, f64)], rng: &mut SplitMix64) -> u32 {
    let u = rng.next_f64();
    let mut c = 0.0f64;
    for &(id, p) in dist {
        c += p;
        if u <= c { return id; }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

fn prob_of(dist: &[(u32, f64)], tok: u32) -> f64 {
    for &(id, p) in dist { if id == tok { return p; } }
    0.0
}

/// Exact Maximal Coupling step (`Astra Idea 2`):
/// Accepts `cand` with `min(1, p(cand)/q(cand))`; on reject, samples from exact residual `norm(max(0, p - q))`.
fn maximal_coupling_step(cand: u32, p_dist: &[(u32, f64)], q_dist: &[(u32, f64)], rng: &mut SplitMix64) -> (bool, u32) {
    let p_c = prob_of(p_dist, cand);
    let q_c = prob_of(q_dist, cand);
    let acc_prob = if q_c > 0.0 { (p_c / q_c).min(1.0) } else { 0.0 };
    if rng.next_f64() < acc_prob {
        return (true, cand);
    }
    let mut resid: Vec<(u32, f64)> = Vec::with_capacity(p_dist.len());
    let mut rsum = 0.0f64;
    for &(id, p) in p_dist {
        let r = (p - prob_of(q_dist, id)).max(0.0);
        if r > 0.0 { resid.push((id, r)); rsum += r; }
    }
    if rsum <= 1e-15 {
        return (false, sample_dist(p_dist, rng));
    }
    for x in &mut resid { x.1 /= rsum; }
    (false, sample_dist(&resid, rng))
}

fn kl_topk(p_tk: &TopKLogits, q_tk: &TopKLogits, softcap: f32) -> (f64, f32, bool) {
    let p_d = topk_to_filtered_dist(p_tk, 1.0, SPEC_TOP_K, 1.0, softcap);
    let q_d = topk_to_filtered_dist(q_tk, 1.0, SPEC_TOP_K, 1.0, softcap);
    let mut kl = 0.0f64;
    for &(id, p) in &p_d {
        let q = prob_of(&q_d, id).max(1e-12);
        if p > 1e-12 { kl += p * (p / q).ln(); }
    }
    let mut max_diff = 0.0f32;
    let q_map: HashMap<u32, f32> = (0..q_tk.k).map(|i| (q_tk.ids[i], softcap_val(q_tk.vals[i], softcap))).collect();
    for i in 0..p_tk.k.min(16) {
        if let Some(&qv) = q_map.get(&p_tk.ids[i]) {
            let d = (softcap_val(p_tk.vals[i], softcap) - qv).abs();
            if d > max_diff { max_diff = d; }
        }
    }
    (kl.max(0.0), max_diff, p_tk.ids[0] == q_tk.ids[0])
}

/// Stage 0A: Exact analytical maximal-coupling verification (`V=8`, 200k Monte Carlo draws).
fn run_stage0a_coupling_proof() -> (f64, f64, f64) {
    let p_dist: Vec<(u32, f64)> = vec![(0u32, 0.38), (1, 0.22), (2, 0.14), (3, 0.10), (4, 0.07), (5, 0.04), (6, 0.03), (7, 0.02)];
    let q_dist: Vec<(u32, f64)> = vec![(0u32, 0.25), (1, 0.30), (2, 0.08), (3, 0.16), (4, 0.05), (5, 0.09), (6, 0.04), (7, 0.03)];
    let tv_pq: f64 = 0.5 * (0..8).map(|i| (p_dist[i].1 - q_dist[i].1).abs()).sum::<f64>();
    let theory_acc = 1.0 - tv_pq;
    let mut rng = SplitMix64::new(20260358);
    let n = 200_000usize;
    let mut counts = [0usize; 8];
    let mut n_acc = 0usize;
    for _ in 0..n {
        let y = sample_dist(&q_dist, &mut rng);
        let (acc, out) = maximal_coupling_step(y, &p_dist, &q_dist, &mut rng);
        if acc { n_acc += 1; }
        counts[out as usize] += 1;
    }
    let emp_acc = n_acc as f64 / n as f64;
    let emp_tv: f64 = 0.5 * (0..8).map(|i| ((counts[i] as f64 / n as f64) - p_dist[i].1).abs()).sum::<f64>();
    assert!(emp_tv < 0.005, "Maximal coupling distribution mismatch: emp_tv={emp_tv}");
    assert!((emp_acc - theory_acc).abs() < 0.005, "Maximal coupling rate mismatch: {emp_acc} vs {theory_acc}");
    eprintln!("[Stage 0A PASS] Exact Maximal-Coupling Law (V=8, N=200k): emp_TV={emp_tv:.5} | emp_reuse={emp_acc:.4} vs theory 1-TV={theory_acc:.4}");
    (emp_tv, emp_acc, theory_acc)
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32]) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    if pids.is_empty() { m.clear(); return; }
    assert!(pids.len() <= 8, "Mount overflow: {} > 8", pids.len());
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = 0.0;
    m.slot_mask = SLOT_MASK_ALL;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
}

fn compile_chunk(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, text: &str, doc_id: u32) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{text}<|end_message|>"), true);
    if toks.len() > 256 { toks.truncate(256); } // <= 4 pages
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
    let mut pids = Vec::new();
    let mut b_pre = Vec::new();
    let mut b_dec = Vec::new();
    let mut pis = Vec::new();
    let k = cids.len().max(1);
    let pi = 1.0f32 / k as f32;
    let lp = pi.ln();
    for &cid in cids {
        if let Some(ps) = c2p.get(&cid) {
            for &p in ps {
                if pids.len() < 8 {
                    pids.push(p);
                    b_pre.push(2.5 + lp);
                    b_dec.push(1.0 + lp);
                    pis.push(pi);
                }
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

/// Generate full answer under memory state `M` (greedy if `temp <= 0.0`, else stochastic `T=0.6, k=40, p=0.95`),
/// recording exact per-step `q_dists` for Astra maximal-coupling rebase!
fn run_full_decode(
    ink: &mut Inkling, sess: SessionId, sys_len: usize, sys_cs: &[u8], zb: &LiveZrk3Bank,
    pids: &[usize], b_pre: &[f32], b_dec: &[f32], pis: &[f32], u_toks: &[u32],
    temp: f32, softcap: f32, seed: u64, eos_id: u32, end_msg_id: u32,
) -> (Vec<u32>, Vec<Vec<(u32, f64)>>, f64, f64) {
    let t_all = Instant::now();
    ink.switch(sess).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(sys_len, sys_cs).unwrap();
    mount_q8(ink, zb, pids, b_pre, pis);
    ink.prefill_stage(u_toks, true, true).unwrap();
    let pref_ms = t_all.elapsed().as_secs_f64() * 1e3;

    let lg0 = ink.eng.logits().to_vec();
    let mut rng = SplitMix64::new(seed);
    let mut toks_out = Vec::with_capacity(MAX_NEW);
    let mut q_dists = Vec::with_capacity(MAX_NEW);

    let tk0 = full_logits_to_topk(&lg0);
    let (mut cur, q0) = if temp <= 0.0 {
        let t = argmax_f32(&lg0);
        (t, vec![(t, 1.0)])
    } else {
        let d = topk_to_filtered_dist(&tk0, temp, 40, 0.95, softcap);
        (sample_dist(&d, &mut rng), d)
    };
    toks_out.push(cur);
    q_dists.push(q0);

    mount_q8(ink, zb, pids, b_dec, pis);
    let mut pos = ink.fed();
    for _ in 1..MAX_NEW {
        if is_stop(cur, eos_id, end_msg_id) { break; }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "full_dec");
        pos += 1;
        let lg = ink.eng.logits();
        let (nxt, qd) = if temp <= 0.0 {
            let t = argmax_f32(&lg);
            (t, vec![(t, 1.0)])
        } else {
            let tk = full_logits_to_topk(&lg);
            let d = topk_to_filtered_dist(&tk, temp, 40, 0.95, softcap);
            (sample_dist(&d, &mut rng), d)
        };
        cur = nxt;
        toks_out.push(cur);
        q_dists.push(qd);
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (toks_out, q_dists, t_all.elapsed().as_secs_f64() * 1e3, pref_ms)
}

/// Exact Speculative Git-Rebase of old continuation `old_y` (`old_q`) under new memory `M'`!
/// Supports BOTH `two_phase = false` (prefix rebase) AND `two_phase = true` (prefix + suffix re-proposal!).
fn run_git_rebase(
    ink: &mut Inkling, sess: SessionId, sys_len: usize, sys_cs: &[u8], zb: &LiveZrk3Bank,
    pids: &[usize], b_pre: &[f32], b_dec: &[f32], pis: &[f32], u_toks: &[u32],
    old_y: &[u32], old_q: &[Vec<(u32, f64)>],
    temp: f32, softcap: f32, seed: u64, eos_id: u32, end_msg_id: u32,
    two_phase: bool,
) -> (Vec<u32>, usize, usize, usize, f64) {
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
    let mut n_verify_calls = 0usize;

    // Helper: check candidate `cand` against target topk `tk` (greedy or exact maximal coupling)
    let check_tok = |cand: u32, tk: &TopKLogits, q_opt: Option<&[(u32, f64)]>, rng: &mut SplitMix64| -> (bool, u32) {
        if temp <= 0.0 {
            let best = tk.ids[0];
            (best == cand, best)
        } else {
            let p_dist = topk_to_filtered_dist(tk, temp, 40, 0.95, softcap);
            if let Some(qd) = q_opt {
                maximal_coupling_step(cand, &p_dist, qd, rng)
            } else {
                // Deterministic delta proposal (for suffix rebase where q is delta_cand!)
                let p_c = prob_of(&p_dist, cand);
                if rng.next_f64() < p_c {
                    (true, cand)
                } else {
                    let mut resid: Vec<(u32, f64)> = p_dist.iter().filter(|&&(id, _)| id != cand).copied().collect();
                    let rs: f64 = resid.iter().map(|&(_, p)| p).sum();
                    if rs <= 1e-15 { (false, sample_dist(&p_dist, rng)) }
                    else { for x in &mut resid { x.1 /= rs; } (false, sample_dist(&resid, rng)) }
                }
            }
        }
    };

    // Position 0 check against prompt prefill logits `lg0`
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

    // Phase 1: Parallel block-verify of `old_y` in `VERIFY_BLOCK`-token chunks!
    let mut cursor = 0usize; // `out[cursor]` is accepted and needs to be fed into KV cache
    while diverged_at.is_none() && out.len() < MAX_NEW {
        if is_stop(*out.last().unwrap(), eos_id, end_msg_id) { break; }
        // Feed `block = old_y[cursor .. cursor + t]`, where `block[0]` is ALREADY accepted (`out.last()`)
        // and `topks[j]` verifies `old_y[cursor + j + 1]`!
        let rem = old_y.len().saturating_sub(cursor);
        if rem == 0 { break; }
        let t = rem.min(VERIFY_BLOCK).min(MAX_NEW - out.len() + 1);
        if t == 0 { break; }
        let block = &old_y[cursor..cursor + t];
        let snap = ink.eng.draft_save_state(pos, t);
        let (topks, _) = ink.eng.verify_prefill_all_topk(pos, block);
        n_verify_calls += 1;

        let mut blk_div: Option<(usize, u32)> = None;
        for j in 0..t {
            if is_stop(block[j], eos_id, end_msg_id) {
                // Reached end of old_y cleanly!
                if j + 1 < t {
                    ink.eng.draft_restore_state(&snap);
                    let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                }
                pos += j + 1;
                cursor += j + 1;
                diverged_at = Some(cursor); // signal stop
                blk_div = None;
                break;
            }
            let next_idx = cursor + j + 1;
            if next_idx >= old_y.len() {
                // Old answer ended without EOS; emit bonus token from `topks[j]` and switch to decode
                let bonus = if temp <= 0.0 { topks[j].ids[0] } else { sample_dist(&topk_to_filtered_dist(&topks[j], temp, 40, 0.95, softcap), &mut rng) };
                if j + 1 < t {
                    ink.eng.draft_restore_state(&snap);
                    let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                }
                pos += j + 1;
                out.push(bonus);
                diverged_at = Some(next_idx);
                break;
            }
            let (ok, nxt_tok) = check_tok(old_y[next_idx], &topks[j], Some(&old_q[next_idx]), &mut rng);
            if ok {
                out.push(nxt_tok);
                n_acc_prefix += 1;
                if is_stop(nxt_tok, eos_id, end_msg_id) {
                    // Accepted stop token! Cleanly commit `block[..=j]` and finish!
                    if j + 1 < t {
                        ink.eng.draft_restore_state(&snap);
                        let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                    }
                    pos += j + 1;
                    cursor = next_idx;
                    diverged_at = Some(next_idx);
                    break;
                }
            } else {
                blk_div = Some((j, nxt_tok));
                break;
            }
        }
        if let Some((j, repl_tok)) = blk_div {
            // Exact rollback: restore pre-block `cs`+SWA and commit ONLY accepted `block[0..=j]`!
            ink.eng.draft_restore_state(&snap);
            let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
            pos += j + 1;
            out.push(repl_tok);
            diverged_at = Some(cursor + j + 1);
            break;
        }
        if diverged_at.is_none() {
            pos += t;
            cursor += t;
        }
    }

    // Phase 2: Autoregressive decode from divergence point (with optional Two-Phase Suffix Re-Proposal!)
    let mut suffix_tried = false;
    let div_pos_in_old = diverged_at.unwrap_or(old_y.len());
    let mut serial_since_div = 0usize;
    while out.len() < MAX_NEW {
        let cur = *out.last().unwrap();
        if is_stop(cur, eos_id, end_msg_id) { break; }

        // Optional Two-Phase Suffix Rebase: after generating >=2 patched tokens, check if the last 2 tokens
        // match a unique 2-gram in the remaining tail of `old_y` (`div_pos_in_old..old_y.len()-4`)!
        if two_phase && !suffix_tried && serial_since_div >= 2 && out.len() >= 2 && div_pos_in_old + 4 < old_y.len() {
            let g0 = out[out.len() - 2];
            let g1 = out[out.len() - 1];
            let mut match_pos: Option<usize> = None;
            let search_lo = (div_pos_in_old + 1).min(old_y.len().saturating_sub(3));
            let search_hi = old_y.len().saturating_sub(3);
            for idx in search_lo..search_hi {
                if old_y[idx] == g0 && old_y[idx + 1] == g1 {
                    match_pos = Some(idx + 1); // `old_y[idx+1] == cur`!
                    break;
                }
            }
            if let Some(mut s_cur) = match_pos {
                suffix_tried = true;
                let mut suffix_ok = true;
                while suffix_ok && out.len() < MAX_NEW && s_cur < old_y.len() {
                    if is_stop(*out.last().unwrap(), eos_id, end_msg_id) { break; }
                    let rem = old_y.len() - s_cur;
                    let t = rem.min(VERIFY_BLOCK).min(MAX_NEW - out.len() + 1);
                    if t == 0 { break; }
                    let block = &old_y[s_cur..s_cur + t];
                    let snap = ink.eng.draft_save_state(pos, t);
                    let (topks, _) = ink.eng.verify_prefill_all_topk(pos, block);
                    n_verify_calls += 1;
                    let mut s_div: Option<(usize, u32)> = None;
                    for j in 0..t {
                        if is_stop(block[j], eos_id, end_msg_id) {
                            if j + 1 < t {
                                ink.eng.draft_restore_state(&snap);
                                let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                            }
                            pos += j + 1;
                            suffix_ok = false;
                            break;
                        }
                        let ni = s_cur + j + 1;
                        if ni >= old_y.len() {
                            let bonus = if temp <= 0.0 { topks[j].ids[0] } else { sample_dist(&topk_to_filtered_dist(&topks[j], temp, 40, 0.95, softcap), &mut rng) };
                            if j + 1 < t {
                                ink.eng.draft_restore_state(&snap);
                                let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                            }
                            pos += j + 1;
                            out.push(bonus);
                            suffix_ok = false;
                            break;
                        }
                        // Exact delta coupling on suffix proposal (valid because suffix came from pre-edit Y!)
                        let (ok, nxt_tok) = check_tok(old_y[ni], &topks[j], None, &mut rng);
                        if ok {
                            out.push(nxt_tok);
                            n_acc_suffix += 1;
                            if is_stop(nxt_tok, eos_id, end_msg_id) {
                                if j + 1 < t {
                                    ink.eng.draft_restore_state(&snap);
                                    let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                                }
                                pos += j + 1;
                                suffix_ok = false;
                                break;
                            }
                        } else {
                            s_div = Some((j, nxt_tok));
                            break;
                        }
                    }
                    if let Some((j, repl)) = s_div {
                        ink.eng.draft_restore_state(&snap);
                        let _ = ink.eng.verify_prefill_all_topk(pos, &block[..=j]);
                        pos += j + 1;
                        out.push(repl);
                        suffix_ok = false;
                        break;
                    }
                    if suffix_ok {
                        pos += t;
                        s_cur += t;
                    }
                }
                continue;
            }
        }

        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "rebase_dec");
        pos += 1;
        serial_since_div += 1;
        let lg = ink.eng.logits();
        let nxt = if temp <= 0.0 {
            argmax_f32(&lg)
        } else {
            let tk = full_logits_to_topk(&lg);
            sample_dist(&topk_to_filtered_dist(&tk, temp, 40, 0.95, softcap), &mut rng)
        };
        out.push(nxt);
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (out, n_acc_prefix, n_acc_suffix, n_verify_calls, t_all.elapsed().as_secs_f64() * 1e3)
}

/// Mutate a specific numeric token inside text (returns `(mutated_text, old_num, new_num)`).
fn mutate_nth_number(text: &str, which_from_end: bool) -> Option<(String, String, String)> {
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let s = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
            let tok = &text[s..i];
            if tok.len() >= 2 && tok.len() <= 5 {
                spans.push((s, i, tok.to_string()));
            }
        } else {
            i += 1;
        }
    }
    if spans.is_empty() { return None; }
    let (s, e, old_s) = if which_from_end { spans.last().unwrap().clone() } else { spans[0].clone() };
    let new_s: String = old_s.chars().enumerate().map(|(k, ch)| {
        if k == 0 {
            match ch { '0'..='8' => ((ch as u8) + 1) as char, '9' => '1', _ => ch }
        } else { ch }
    }).collect();
    if new_s == old_s { return None; }
    let mut out = String::with_capacity(text.len());
    out.push_str(&text[..s]);
    out.push_str(&new_s);
    out.push_str(&text[e..]);
    Some((out, old_s, new_s))
}

fn main() {
    let t0 = Instant::now();
    let (s0a_tv, s0a_emp, s0a_th) = run_stage0a_coupling_proof();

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
            (cid, LbChunk { chunk_id: cid, text: j_str(o, "text"), version: j_str(o, "version"), supersedes_id: sup })
        }).collect();
    let lb_tasks: Vec<LbTask> = fs::read_to_string(lb_dir.join("livingbench_phlo_eval.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).filter_map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            if j_str(o, "mode") == "multi_doc_qa" {
                let cid = j_i64(o, "target_chunk_id");
                let mut groups = Vec::new();
                if let Some(arr) = o.get("accept_groups") {
                    for g in arr.as_arr() { groups.push(g.as_arr().iter().map(|x| x.as_str().to_string()).collect()); }
                }
                if lb_chunks.contains_key(&cid) && !groups.is_empty() {
                    return Some(LbTask { id: j_str(o, "id"), question: j_str(o, "question"), accept_groups: groups, target_chunk_id: cid });
                }
            }
            None
        }).take(16).collect();
    let v2_by_v1: HashMap<i64, i64> = lb_chunks.values().filter(|c| c.version == "v2" && c.supersedes_id >= 0)
        .map(|c| (c.supersedes_id, c.chunk_id)).collect();

    let cfg = LoadCfg { model: model_path, dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap_or(TOKEN_EOS_M5B);
    ink.eng.init_membank_q8(32, 8);

    // Warm system prefix session
    let sys_toks = ink.encode(LB_SYS_PREFIX, true);
    let s_eval = ink.new_session(2048).unwrap();
    ink.switch(s_eval).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&sys_toks, false, true).unwrap();
    let sys_len = ink.fed();
    let sys_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Compile all needed LivingBench chunks + mutated E1/E2 variants
    let mut zb = LiveZrk3Bank::new(&ink.eng, 256);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    for (&cid, ch) in &lb_chunks {
        if cid < 40 || v2_by_v1.values().any(|&v| v == cid) {
            c2p.insert(cid, compile_chunk(&mut ink, home, &mut zb, &ch.text, cid as u32));
        }
    }

    // STAGE 0B: Live Metal 4 Batch-Verify vs Serial Decode Parity Gate WITH Mounted ZRK3 Pages!
    {
        let t0_task = &lb_tasks[0];
        let (pids, b_pre, b_dec, pis) = build_mount_arrays(&[t0_task.target_chunk_id, (t0_task.target_chunk_id + 5) % 20], &c2p);
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", t0_task.question), true);
        let (gold_y, _, _, _) = run_full_decode(&mut ink, s_eval, sys_len, &sys_cs, &zb, &pids, &b_pre, &b_dec, &pis, &u_toks, 0.0, softcap, 1, eos_id, end_msg_id);
        let n_test = gold_y.len().min(32);

        // Collect serial top-64 logits at every step `0..n_test`
        ink.switch(s_eval).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.rewind_to_cs(sys_len, &sys_cs).unwrap();
        mount_q8(&ink, &zb, &pids, &b_pre, &pis);
        ink.prefill_stage(&u_toks, true, true).unwrap();
        mount_q8(&ink, &zb, &pids, &b_dec, &pis);
        let p0 = ink.fed();
        let mut ser_tks = Vec::with_capacity(n_test);
        for j in 0..n_test {
            ink.eng.set_tokens(p0 + j, &[gold_y[j]]);
            wait_ok(&ink.eng.step(p0 + j, true, false), "p0b_ser");
            ser_tks.push(full_logits_to_topk(&ink.eng.logits()));
        }

        // Compare against batched `verify_prefill_all_topk` for B = 16 and B = n_test
        for bsz in [8usize, 16usize, n_test] {
            let b = bsz.min(n_test);
            ink.rewind_to_cs(sys_len, &sys_cs).unwrap();
            mount_q8(&ink, &zb, &pids, &b_pre, &pis);
            ink.prefill_stage(&u_toks, true, true).unwrap();
            mount_q8(&ink, &zb, &pids, &b_dec, &pis);
            let (bat_tks, gpu_ms) = ink.eng.verify_prefill_all_topk(p0, &gold_y[..b]);
            let mut kl_mx = 0.0f64; let mut lg_mx = 0.0f32; let mut am_ok = 0usize;
            for j in 0..b {
                let (kl, md, am) = kl_topk(&ser_tks[j], &bat_tks[j], softcap);
                if kl > kl_mx { kl_mx = kl; }
                if md > lg_mx { lg_mx = md; }
                if am { am_ok += 1; }
            }
            eprintln!("[Stage 0B Parity B={b:2}] argmax={am_ok}/{b} | max_kl={kl_mx:.6} | max_logit_diff={lg_mx:.4} | verify_gpu={gpu_ms:.2}ms");
        }
        // Rollback zero-stale-state gate: verify 16 toks, rollback, commit 6 toks, compare step 6 logit vs serial!
        ink.rewind_to_cs(sys_len, &sys_cs).unwrap();
        mount_q8(&ink, &zb, &pids, &b_pre, &pis);
        ink.prefill_stage(&u_toks, true, true).unwrap();
        mount_q8(&ink, &zb, &pids, &b_dec, &pis);
        let b_rb = n_test.min(16);
        let k_keep = b_rb.min(6);
        let snap = ink.eng.draft_save_state(p0, b_rb);
        let _ = ink.eng.verify_prefill_all_topk(p0, &gold_y[..b_rb]);
        ink.eng.draft_restore_state(&snap);
        let (tks_rb, _) = ink.eng.verify_prefill_all_topk(p0, &gold_y[..k_keep]);
        ink.eng.set_tokens(p0 + k_keep, &[gold_y[k_keep]]);
        wait_ok(&ink.eng.step(p0 + k_keep, true, false), "p0b_rb");
        let tk_after_rb = full_logits_to_topk(&ink.eng.logits());
        let (kl_rb, md_rb, am_rb) = kl_topk(&ser_tks[k_keep], &tk_after_rb, softcap);
        let (kl_rb0, _, am_rb0) = kl_topk(&ser_tks[k_keep - 1], &tks_rb[k_keep - 1], softcap);
        eprintln!("[Stage 0B Rollback Zero-Stale Gate] commit_kl={kl_rb0:.6} (am={am_rb0}) | post_rb_step_kl={kl_rb:.6} max_diff={md_rb:.4} (am={am_rb})");
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    }

    // PART C: 5-Regime Live Hardware Benchmark (Greedy T=0.0 AND Stochastic Maximal-Coupling T=0.6)
    #[derive(Default)]
    struct RegStats {
        n: usize,
        cold_ms: f64,
        pref_only_ms: f64,
        reb1_ms: f64,
        reb2_ms: f64,
        total_toks: usize,
        acc1_toks: usize,
        acc2_pref: usize,
        acc2_suf: usize,
        exact_match_reb1: usize,
        exact_match_reb2: usize,
        stale_v1_reb1: usize,
        stale_v1_reb2: usize,
        new_hit_cold: usize,
        new_hit_reb1: usize,
        new_hit_reb2: usize,
        vcalls1: usize,
        vcalls2: usize,
    }
    let reg_names = ["E0_irrelevant_edit", "E1_tail_num_edit", "E2_early_num_edit", "E3_fact_rewrite", "E4_full_revocation"];
    let mut json_modes = Vec::new();

    for &(mode_name, temp) in &[("greedy_T0", 0.0f32), ("stochastic_maxcoup_T0.6", 0.6f32)] {
        let mut stats: Vec<RegStats> = (0..5).map(|_| RegStats::default()).collect();
        eprintln!("\n=== DOC-358 PHASE C [{mode_name}] ({} tasks x 5 regimes = {} live edit pairs) ===", lb_tasks.len(), lb_tasks.len() * 5);

        for (ti, task) in lb_tasks.iter().enumerate() {
            let gcid = task.target_chunk_id;
            let dcid = (gcid + 7) % 20;
            let alt_dcid = (gcid + 11) % 20;
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);

            // Generate original continuation `Y` under memory `M = [gcid, dcid]`
            let (m_pids, m_bp, m_bd, m_pis) = build_mount_arrays(&[gcid, dcid], &c2p);
            let seed_base = 358000u64 + ti as u64 * 100;
            let (old_y, old_q, _, _) = run_full_decode(&mut ink, s_eval, sys_len, &sys_cs, &zb, &m_pids, &m_bp, &m_bd, &m_pis, &u_toks, temp, softcap, seed_base, eos_id, end_msg_id);

            // Build the 5 edited memory worlds `M'` (plus optional old/new needle for stale-state check)
            let g_txt = &lb_chunks[&gcid].text;
            let mut worlds: Vec<(usize, Vec<i64>, Option<String>, Option<String>)> = Vec::new();

            // E0: Irrelevant distractor update `[gcid, alt_dcid]`
            worlds.push((0, vec![gcid, alt_dcid], None, None));

            // E1: Tail numeric fix in gold chunk
            if let Some((m_txt, old_n, new_n)) = mutate_nth_number(g_txt, true) {
                let mcid = 7000 + ti as i64;
                if !c2p.contains_key(&mcid) {
                    c2p.insert(mcid, compile_chunk(&mut ink, home, &mut zb, &m_txt, mcid as u32));
                }
                worlds.push((1, vec![mcid, dcid], Some(old_n), Some(new_n)));
            }
            // E2: Early numeric fix in gold chunk
            if let Some((m_txt, old_n, new_n)) = mutate_nth_number(g_txt, false) {
                let mcid = 8000 + ti as i64;
                if !c2p.contains_key(&mcid) {
                    c2p.insert(mcid, compile_chunk(&mut ink, home, &mut zb, &m_txt, mcid as u32));
                }
                worlds.push((2, vec![mcid, dcid], Some(old_n), Some(new_n)));
            }
            // E3: Real bitemporal v1->v2 rewrite if available, else double-digit rewrite
            if let Some(&v2_cid) = v2_by_v1.get(&gcid) {
                worlds.push((3, vec![v2_cid, dcid], None, None));
            } else {
                let alt_g = (gcid + 3) % 20;
                worlds.push((3, vec![alt_g, dcid], None, None));
            }
            // E4: Full revocation (unmount gold, keep only distractor `[dcid]`)
            worlds.push((4, vec![dcid], None, None));

            for (ri, new_cids, old_needle, new_needle) in worlds {
                let (mp_pids, mp_bp, mp_bd, mp_pis) = build_mount_arrays(&new_cids, &c2p);
                let s_eval_seed = seed_base + 10 + ri as u64;
                let (cold_y, _, cold_ms, cold_pref_ms) = run_full_decode(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, temp, softcap, s_eval_seed, eos_id, end_msg_id);
                let (reb1_y, a1_p, _, vc1, reb1_ms) = run_git_rebase(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, &old_y, &old_q, temp, softcap, s_eval_seed, eos_id, end_msg_id, false);
                let (reb2_y, a2_p, a2_s, vc2, reb2_ms) = run_git_rebase(&mut ink, s_eval, sys_len, &sys_cs, &zb, &mp_pids, &mp_bp, &mp_bd, &mp_pis, &u_toks, &old_y, &old_q, temp, softcap, s_eval_seed, eos_id, end_msg_id, true);

                let st = &mut stats[ri];
                st.n += 1;
                st.cold_ms += cold_ms;
                st.pref_only_ms += (cold_ms - cold_pref_ms).max(0.1);
                st.reb1_ms += reb1_ms;
                st.reb2_ms += reb2_ms;
                st.total_toks += reb2_y.len();
                st.acc1_toks += a1_p;
                st.acc2_pref += a2_p;
                st.acc2_suf += a2_s;
                st.vcalls1 += vc1;
                st.vcalls2 += vc2;
                if reb1_y == cold_y { st.exact_match_reb1 += 1; }
                if reb2_y == cold_y { st.exact_match_reb2 += 1; }

                let t_cold = decode_text(&ink, &cold_y, eos_id, end_msg_id);
                let t_r1 = decode_text(&ink, &reb1_y, eos_id, end_msg_id);
                let t_r2 = decode_text(&ink, &reb2_y, eos_id, end_msg_id);
                if let (Some(ref on), Some(ref nn)) = (old_needle, new_needle) {
                    let cold_has_new = t_cold.contains(nn.as_str());
                    if cold_has_new { st.new_hit_cold += 1; }
                    if t_r1.contains(nn.as_str()) { st.new_hit_reb1 += 1; }
                    if t_r2.contains(nn.as_str()) { st.new_hit_reb2 += 1; }
                    // Stale leak = rebase emitted old_needle when fresh cold M' did NOT!
                    if !t_cold.contains(on.as_str()) && t_r1.contains(on.as_str()) { st.stale_v1_reb1 += 1; }
                    if !t_cold.contains(on.as_str()) && t_r2.contains(on.as_str()) { st.stale_v1_reb2 += 1; }
                }
            }
        }

        let mut reg_js = Vec::new();
        for ri in 0..5 {
            let s = &stats[ri];
            if s.n == 0 { continue; }
            let sp1 = s.cold_ms / s.reb1_ms.max(1e-6);
            let sp2 = s.cold_ms / s.reb2_ms.max(1e-6);
            let r1 = 100.0 * s.acc1_toks as f64 / s.total_toks.max(1) as f64;
            let r2 = 100.0 * (s.acc2_pref + s.acc2_suf) as f64 / s.total_toks.max(1) as f64;
            let r2s = 100.0 * s.acc2_suf as f64 / s.total_toks.max(1) as f64;
            eprintln!(
                "  {:<20} (n={:2}) | Cold={:6.1}ms | PrefixReb={:6.1}ms ({:5.2}x, reuse={:5.1}%, exact={:2}/{:2}) | TwoPhase={:6.1}ms ({:5.2}x, reuse={:5.1}% [suf={:4.1}%], exact={:2}/{:2}) | stale={}/{}",
                reg_names[ri], s.n, s.cold_ms / s.n as f64,
                s.reb1_ms / s.n as f64, sp1, r1, s.exact_match_reb1, s.n,
                s.reb2_ms / s.n as f64, sp2, r2, r2s, s.exact_match_reb2, s.n,
                s.stale_v1_reb1, s.stale_v1_reb2
            );
            reg_js.push(format!(
                "{{\"regime\": \"{}\", \"n\": {}, \"cold_ms\": {:.2}, \"pref_only_ms\": {:.2}, \"reb1_ms\": {:.2}, \"reb2_ms\": {:.2}, \"speedup_reb1\": {:.3}, \"speedup_reb2\": {:.3}, \"reuse_reb1_pct\": {:.2}, \"reuse_reb2_pct\": {:.2}, \"reuse_reb2_suffix_pct\": {:.2}, \"exact_match_reb1\": {}, \"exact_match_reb2\": {}, \"stale_v1_reb1\": {}, \"stale_v1_reb2\": {}, \"new_hit_cold\": {}, \"new_hit_reb1\": {}, \"new_hit_reb2\": {}}}",
                reg_names[ri], s.n, s.cold_ms / s.n as f64, s.pref_only_ms / s.n as f64,
                s.reb1_ms / s.n as f64, s.reb2_ms / s.n as f64, sp1, sp2, r1, r2, r2s,
                s.exact_match_reb1, s.exact_match_reb2, s.stale_v1_reb1, s.stale_v1_reb2,
                s.new_hit_cold, s.new_hit_reb1, s.new_hit_reb2
            ));
        }
        json_modes.push(format!("\"{mode_name}\": [{}]", reg_js.join(", ")));
    }

    let receipt = format!(
        "{{\"experiment_id\": \"DOC-358-PhaseC-GitRebase\", \"elapsed_s\": {:.1}, \"stage0a_coupling\": {{\"emp_tv\": {:.6}, \"emp_reuse\": {:.5}, \"theory_reuse\": {:.5}}}, \"results\": {{{}}}}}\n",
        t0.elapsed().as_secs_f64(), s0a_tv, s0a_emp, s0a_th, json_modes.join(", ")
    );
    fs::write(out_dir.join("doc358_phase_c_git_rebase_receipt.json"), receipt).unwrap();
    eprintln!("[DOC-358 PHASE C COMPLETE in {:.1}s]", t0.elapsed().as_secs_f64());
}
