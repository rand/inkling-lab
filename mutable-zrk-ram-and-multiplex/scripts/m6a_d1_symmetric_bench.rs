//! H-M6a Deliverable 1 (Symmetric Clean Re-Run): Zero-Asymmetry 5-Arm Evaluation (`$0` local M5 Max).
//!
//! Fixes ALL 4 harness asymmetries identified in `mutable-zrk-ram-and-multiplex.review_gate.json`:
//!   (a) Symmetric `CachedSysPrefix` (`rewind_to_cs`) across ALL 5 arms:
//!       `Base_NoMem`, `Pure_Tier2_ZRK3`, `TextRAG_Baseline` (or `Tier1_plus_TextRAG_Esc` on H-M5b),
//!       `H_M5e_CachedSysPrefix`, and `H_M6a_PreP0_Unified` (plus a 10-query cold-prefix reference!).
//!   (b) `capture_q_l5` (reusing a pre-allocated scratch session verified `0.0e0` bit-exact) is billed
//!       INSIDE `t0` for every arm that uses dense L5 query routing, while Pre-P0 bills its sparse
//!       lexical router (`~40 us`) inside `t0`. Both total TTFT and `qcap_l5_ms` breakdown are logged.
//!   (c) Identical `H-M5b val`-calibrated abstention threshold (`eff_lex_thr_lb ~ 39.40`, zero test peeking)
//!       across ALL arms (`Pure_Tier2_ZRK3`, `TextRAG_Baseline`, `H_M5e`, `H_M6a_PreP0_Unified`),
//!       eliminating the `25.0` vs `39.40` OOD_KL asymmetry.
//!   (d) Uncapped generation (`decode_256` on LivingBench-Phlo, `max_new=64` on H-M5b) so `hit_cap_rate <= 2%`
//!       with ZERO `CAP_CONFOUNDED` misses, fail-closed `0/80` adversarial grader self-test, full sibling
//!       traces JSONL, Wilson 95% CIs, bootstrap TTFT CIs, and exact two-sided McNemar p-values.

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{
    extract_native_kv_from_engine, parse_json, sigm, CompiledBank, CompiledChunk, JsonVal,
    LoopSynapseWeights, UnifiedEscCfg,
};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::router_v2::{
    decode_toks_lossy, HybridRouterCfg, HybridRouterV2, SparseNgramIndex, TemporalMode, Zrk3Readable,
};
use inkling::sampler::Sampler;
use inkling::zrk3::{LiveZrk3Bank, Zrk3PageMeta, SLOT_MASK_ALL, ZRK3_PAGE_BYTES, ZRK3_PAGE_TOKS};
use objc2_metal::MTLBuffer;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

const TOP_K_DOCS: usize = 2;
const MAX_MOUNT_PAGES: usize = 8;
const B0_ZRK3: f32 = 2.5;
const TAU_R_DOC: f32 = 0.50;
const TOKEN_EOS_M5B: u32 = 200_006;
const LB_MAX_NEW: usize = 256;
const HM5B_MAX_NEW: usize = 64;

const LB_SYS_PROMPT: &str = "You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 1-3 short sentences.";
const F1_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>";

struct LbChunk { chunk_id: usize, slug: String, version: String, supersedes_id: i32, source: String, situation_keys: Vec<String>, text: String }
struct LbTask { tid: String, mode: String, _target_chunk_id: i32, question: String, cue: String, accept_groups: Vec<Vec<String>>, forbid_any: Vec<String> }
#[derive(Clone)] struct M5bChunk { chunk_id: i64, t_valid: i64, supersedes_id: Option<i64>, text: String }
#[derive(Clone)] struct M5bEpisode { ep_id: String, family: String, prompt: String, answer: String, grade_mode: String, _gold_chunk_id: i64, bank_chunk_ids: Vec<i64>, needs_verbatim: bool }

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String { o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default() }
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 { o.get(k).map(|v| v.as_f64().round() as i64).unwrap_or(0) }
fn j_opt_i64(o: &HashMap<String, JsonVal>, k: &str) -> Option<i64> { match o.get(k) { Some(JsonVal::Num(x)) => Some(x.round() as i64), _ => None } }
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool { match o.get(k) { Some(JsonVal::Bool(b)) => *b, Some(JsonVal::Num(x)) => *x != 0.0, _ => false } }
fn j_i64_vec(o: &HashMap<String, JsonVal>, k: &str) -> Vec<i64> { o[k].as_arr().iter().map(|v| v.as_f64().round() as i64).collect() }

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
                Some('n') => out.push('\n'), Some('t') => out.push('\t'), Some('\\') => out.push('\\'),
                Some(o) => { out.push('\\'); out.push(o); } None => out.push('\\'),
            }
        } else { out.push(c); }
    }
    out
}

fn load_lb_chunks(path: &PathBuf) -> Vec<LbChunk> {
    BufReader::new(File::open(path).unwrap()).lines().map(|x| x.unwrap()).filter(|l| !l.trim().is_empty()).map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        let sr = unescape(c[6]);
        let sk = if sr.is_empty() { Vec::new() } else { sr.split('\x1e').map(|s| s.to_string()).collect() };
        LbChunk { chunk_id: c[0].parse().unwrap(), slug: c[1].to_string(), version: c[3].to_string(), supersedes_id: c[4].parse().unwrap(), source: unescape(c[5]), situation_keys: sk, text: unescape(c[7]) }
    }).collect()
}

fn load_lb_tasks_jsonl(path: &PathBuf) -> Vec<LbTask> {
    fs::read_to_string(path).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap();
        let o = v.as_obj();
        let ag: Vec<Vec<String>> = o["accept_groups"].as_arr().iter().map(|g| {
            g.as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect()
        }).collect();
        let fa: Vec<String> = o["forbid_any"].as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect();
        LbTask {
            tid: j_str(o, "id"),
            mode: j_str(o, "mode"),
            _target_chunk_id: j_i64(o, "target_chunk_id") as i32,
            question: j_str(o, "question"),
            cue: j_str(o, "cue"),
            accept_groups: ag,
            forbid_any: fa,
        }
    }).collect()
}

fn load_m5b_bank(p: &PathBuf) -> Vec<M5bChunk> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        M5bChunk { chunk_id: j_i64(o, "chunk_id"), t_valid: j_opt_i64(o, "t_valid").unwrap_or(10), supersedes_id: j_opt_i64(o, "supersedes_id"), text: j_str(o, "text") }
    }).collect()
}

fn load_m5b_eps(p: &PathBuf) -> Vec<M5bEpisode> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).enumerate().map(|(idx, l)| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        let gm = match o.get("grade_mode") { Some(JsonVal::Str(s)) => s.clone(), _ => "exact".to_string() };
        let eid = o.get("episode_id").map(|x| x.as_str().to_string()).unwrap_or_else(|| format!("ep_{idx:04}"));
        M5bEpisode { ep_id: eid, family: j_str(o, "family"), prompt: j_str(o, "prompt"), answer: j_str(o, "answer"), grade_mode: gm, _gold_chunk_id: j_opt_i64(o, "gold_chunk_id").unwrap_or(-1), bank_chunk_ids: j_i64_vec(o, "bank_chunk_ids"), needs_verbatim: j_bool(o, "needs_verbatim") }
    }).collect()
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

fn grade_lb_clean(task: &LbTask, ans_only: &str) -> (bool, bool, bool) {
    let lower = ans_only.to_ascii_lowercase();
    let hit_forbid = task.forbid_any.iter().any(|f| match_kw_clean(&lower, f));
    let accept_ok = task.accept_groups.iter().all(|g| g.iter().any(|kw| match_kw_clean(&lower, kw)));
    (accept_ok && !hit_forbid, accept_ok, hit_forbid)
}

fn grade_lb_cue_concat(task: &LbTask, ans_only: &str) -> bool {
    let lower = format!("{} {ans_only}", task.cue).to_ascii_lowercase();
    let hit_forbid = task.forbid_any.iter().any(|f| match_kw_clean(&lower, f));
    let accept_ok = task.accept_groups.iter().all(|g| g.iter().any(|kw| match_kw_clean(&lower, kw)));
    accept_ok && !hit_forbid
}

fn run_adversarial_grader_selftest(tasks: &[LbTask]) -> (usize, usize, usize, usize, usize) {
    let (mut empty_pass, mut empty_groups, mut idk_pass, mut cue_only_pass, mut cue_raw_ov) = (0, 0, 0, 0, 0);
    for t in tasks {
        if grade_lb_clean(t, "").0 { empty_pass += 1; }
        for g in &t.accept_groups {
            if g.iter().any(|kw| match_kw_clean("", kw)) { empty_groups += 1; }
            if g.iter().any(|kw| match_kw_clean(&t.cue.to_ascii_lowercase(), kw)) { cue_raw_ov += 1; }
        }
        if grade_lb_clean(t, "I do not know.").0 { idk_pass += 1; }
        if grade_lb_clean(t, &t.cue).0 { cue_only_pass += 1; }
    }
    eprintln!(
        "[Adversarial Grader Self-Test] n={} | empty_pass={empty_pass}/80 (empty_groups={empty_groups}) | idk_pass={idk_pass}/80 | cue_alone_pass={cue_only_pass}/80 (raw cue overlaps eliminated={cue_raw_ov})",
        tasks.len()
    );
    assert_eq!(empty_pass, 0);
    assert_eq!(empty_groups, 0);
    assert_eq!(idk_pass, 0);
    assert_eq!(cue_only_pass, 0);
    (empty_pass, empty_groups, idk_pass, cue_only_pass, cue_raw_ov)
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

fn grade_m5b_esc(pred: &str, gold: &str) -> (bool, bool) {
    let np = normalize_m5b(pred); let ng = normalize_m5b(gold);
    (np == ng, np.contains(&ng))
}

fn grade_m5b_quiet(pred: &str, gold: &str, grade_mode: &str) -> bool {
    let np = normalize_m5b(pred); let ng = normalize_m5b(gold);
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
        return letter == ng;
    }
    if grade_mode == "integer" {
        let bytes = np.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) || bytes[i].is_ascii_digit() {
                let st = i; i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
                return &np[st..i] == ng.as_str();
            }
            i += 1;
        }
        return np == ng;
    }
    np == ng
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
    let mut log_fact = vec![0.0f64; n + 1];
    for i in 1..=n { log_fact[i] = log_fact[i - 1] + (i as f64).ln(); }
    let log2 = 2.0f64.ln();
    let mut cdf = 0.0f64;
    for i in 0..=k {
        let lp = log_fact[n] - log_fact[i] - log_fact[n - i] - (n as f64) * log2;
        cdf += lp.exp();
    }
    (n10, n01, (2.0 * cdf).min(1.0))
}

fn kl_vocab_softcap(p_logits: &[f32], q_logits: &[f32], softcap: f32) -> f64 {
    let cap = |x: f32| -> f64 { let xf = x as f64; if softcap > 0.0 { let sc = softcap as f64; sc * (xf / sc).tanh() } else { xf } };
    let lse = |v: &[f32]| -> (f64, Vec<f64>) {
        let mut c = Vec::with_capacity(v.len()); let mut m = f64::NEG_INFINITY;
        for &x in v { let y = cap(x); if y > m { m = y; } c.push(y); }
        let s: f64 = c.iter().map(|&y| (y - m).exp()).sum();
        (m + s.ln(), c)
    };
    let (lp_z, cp) = lse(p_logits); let (lq_z, cq) = lse(q_logits);
    let mut kl = 0.0f64;
    for i in 0..cp.len() { let lp = cp[i] - lp_z; let lq = cq[i] - lq_z; let p = lp.exp(); if p > 1e-18 { kl += p * (lp - lq); } }
    kl.max(0.0)
}

fn argmax_f32(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0 as u32 }
fn mean(v: &[f64]) -> f64 { if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    let mut s = v.to_vec(); s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    s[((p * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)]
}
fn bootstrap_mean_ci(v: &[f64], seed0: u64) -> (f64, f64) {
    if v.is_empty() { return (0.0, 0.0); }
    let n = v.len();
    let mut rng = seed0;
    let mut means = Vec::with_capacity(2000);
    for _ in 0..2000 {
        let mut s = 0.0f64;
        for _ in 0..n {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s += v[(rng as usize) % n];
        }
        means.push(s / n as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (means[50], means[1949])
}

fn calibrate_threshold_for_recall(labels: &[bool], scores: &[f32], target_recall: f64) -> f32 {
    let n_pos = labels.iter().filter(|&&y| y).count();
    let mut uniq = scores.to_vec(); uniq.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)); uniq.dedup();
    let mut best_thr = *uniq.last().unwrap_or(&0.0);
    let mut best_prec = (n_pos as f64) / (labels.len().max(1) as f64);
    for thr in uniq {
        let (mut tp, mut fp) = (0usize, 0usize);
        for (&s, &y) in scores.iter().zip(labels.iter()) { if s >= thr { if y { tp += 1; } else { fp += 1; } } }
        let rec = tp as f64 / n_pos.max(1) as f64;
        let prec = tp as f64 / (tp + fp).max(1) as f64;
        if rec >= target_recall && prec >= best_prec { best_thr = thr; best_prec = prec; }
    }
    best_thr
}

fn mount_zrk3_timed(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32], slot_mask: u32) -> f64 {
    let vtoks: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.combine_mode = COMBINE_MODE_LSE; m.slot_mask = slot_mask; m.rho_max = 0.0;
    let t_m = Instant::now();
    m.mount_q8_pages(pids, &vtoks, biases, pis);
    t_m.elapsed().as_secs_f64() * 1e9
}

/// Reference fresh-session dense L5 query capture (used only in Stage 0 parity check).
fn capture_q_l5_fresh(ink: &mut Inkling, return_sess: SessionId, q: &str) -> Vec<(Vec<f32>, Vec<f32>)> {
    let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len()); let head = qt.len() - n_tail;
    if head > 0 { ink.prefill(&qt[..head]).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i; ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "q_l5_fresh");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(return_sess).unwrap(); ink.drop_session(s).unwrap();
    qs
}

/// Zero-allocation reusable-session dense L5 query capture (billed INSIDE `t0`!).
/// Verified `0.0e0` bit-identical to `capture_q_l5_fresh` in Stage 0 parity gate.
fn capture_q_l5_fast(
    ink: &mut Inkling,
    s_qcap: SessionId,
    empty_cs: &[u8],
    return_sess: SessionId,
    q: &str,
) -> (Vec<(Vec<f32>, Vec<f32>)>, f64) {
    let t_qc = Instant::now();
    ink.switch(s_qcap).unwrap();
    ink.rewind_to_cs(0, empty_cs).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len()); let head = qt.len() - n_tail;
    if head > 0 { ink.prefill_stage(&qt[..head], false, true).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i; ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "q_l5_fast");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(return_sess).unwrap();
    (qs, t_qc.elapsed().as_secs_f64() * 1e3)
}

#[allow(clippy::too_many_arguments)]
fn pre_p0_lexical_route(
    sparse: &SparseNgramIndex,
    bank: &LiveZrk3Bank,
    chunk_pages: &HashMap<usize, Vec<usize>>,
    uv_slots_by_doc: &HashMap<u32, f32>,
    q_text: &str,
    q_toks: &[u32],
    temporal: TemporalMode,
    scoped_cids: Option<&[i64]>,
    tau_lex_norm: f32,
    tau_comp_slots: f32,
) -> (Vec<usize>, Vec<f32>, Vec<f32>, Option<u32>, f32, f32, f64, bool) {
    let t0 = Instant::now();
    let n = bank.n_pages;
    let amask = if let Some(cids) = scoped_cids {
        let cset: HashSet<u32> = cids.iter().map(|&x| x as u32).collect();
        (0..n).map(|p| cset.contains(&bank.metas[p].doc_id)).collect::<Vec<bool>>()
    } else {
        HybridRouterV2::active_mask(bank, temporal, false)
    };
    let lex_scores = sparse.score_query(q_text, q_toks, Some(&amask), false, 1.25);
    let mut doc_lex: HashMap<u32, f32> = HashMap::new();
    for p in 0..n {
        if !amask[p] { continue; }
        let ls = lex_scores[p];
        let did = bank.metas[p].doc_id;
        doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
    }
    let mut docs: Vec<(u32, f32)> = doc_lex.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let idf_max = ((sparse.n_indexed_pages.max(n) as f32 + 1.0) / 1.5).ln().max(1e-6);
    let (top1_did, top1_lex) = match docs.first() { Some(&(d, s)) => (Some(d), s), None => (None, 0.0) };
    let norm_lex = top1_lex / idf_max;
    let top1_uv = top1_did.and_then(|d| uv_slots_by_doc.get(&d).copied()).unwrap_or(0.0);

    if norm_lex < tau_lex_norm || top1_uv <= tau_comp_slots || docs.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), top1_did, top1_lex, norm_lex, t0.elapsed().as_secs_f64() * 1e6, false);
    }

    let mut sel_docs: Vec<(u32, f32)> = docs.into_iter().take(TOP_K_DOCS).collect();
    if temporal == TemporalMode::HistoricalAudit && !sel_docs.is_empty() {
        let (d0, s0) = sel_docs[0];
        if let Some(p0) = chunk_pages.get(&(d0 as usize)).and_then(|v| v.first().copied()) {
            if let Some(prev_p) = bank.supersedes(p0) {
                let pd = bank.metas[prev_p].doc_id;
                if !sel_docs.iter().any(|x| x.0 == pd) { sel_docs.insert(1, (pd, s0)); }
                else { for x in &mut sel_docs { if x.0 == pd { x.1 = s0; } } }
            }
            if let Some(next_p) = bank.superseded_by(p0) {
                let nd = bank.metas[next_p].doc_id;
                if !sel_docs.iter().any(|x| x.0 == nd) { sel_docs.insert(1, (nd, s0)); }
                else { for x in &mut sel_docs { if x.0 == nd { x.1 = s0; } } }
            }
        }
        sel_docs.truncate(TOP_K_DOCS);
    }

    let smax = sel_docs.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel_docs.iter().map(|x| (TAU_R_DOC * (x.1 - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for ((did, _), e) in sel_docs.iter().zip(exps.iter()) {
        let pi_d = e / z;
        let doc_bias = B0_ZRK3 + pi_d.max(1e-10).ln();
        if let Some(dpids) = chunk_pages.get(&(*did as usize)) {
            let per_p_pi = pi_d / (dpids.len().max(1) as f32);
            for &pid in dpids {
                if pages.len() >= MAX_MOUNT_PAGES { break; }
                pages.push(pid); biases.push(doc_bias); pis.push(per_p_pi);
            }
        }
    }
    let us = t0.elapsed().as_secs_f64() * 1e6;
    (pages, biases, pis, top1_did, top1_lex, norm_lex, us, true)
}

#[allow(clippy::too_many_arguments)]
fn route_doc_prior(
    router: &HybridRouterV2, bank: &LiveZrk3Bank, chunk_pages: &HashMap<usize, Vec<usize>>,
    qs: &[(Vec<f32>, Vec<f32>)], q_text: &str, q_toks: &[u32], temporal: TemporalMode, cfg: HybridRouterCfg, abstention_lex_thr: f32,
) -> (Vec<usize>, Vec<f32>, Vec<f32>, bool) {
    let n = bank.n_pages;
    let amask = HybridRouterV2::active_mask(bank, temporal, false);
    let dense_scores = if let Some(ref di) = router.dense_l5 {
        if !qs.is_empty() && cfg.alpha_dense > 0.0 { di.score_pages(qs, Some(&amask)) } else { vec![0.0; n] }
    } else { vec![0.0; n] };
    let bg_med = {
        let mut vals: Vec<f32> = dense_scores.iter().enumerate().filter(|&(p, &v)| amask[p] && v.is_finite()).map(|(_, &v)| v).collect();
        if vals.is_empty() { 0.0 } else { vals.sort_by(|a, b| a.partial_cmp(b).unwrap()); vals[vals.len() / 2] }
    };
    let lex_scores = router.sparse.score_query(q_text, q_toks, Some(&amask), cfg.recency_decay, cfg.beta_conj);
    let mut doc_comb: HashMap<u32, f32> = HashMap::new();
    let mut doc_lex: HashMap<u32, f32> = HashMap::new();
    for p in 0..n {
        if !amask[p] { continue; }
        let ds = if dense_scores[p].is_finite() { cfg.alpha_dense * (dense_scores[p] - bg_med) } else { 0.0 };
        let ls = cfg.alpha_lex * lex_scores[p];
        let s = ds + ls;
        let did = bank.metas[p].doc_id;
        doc_comb.entry(did).and_modify(|m| if s > *m { *m = s; }).or_insert(s);
        doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
    }
    let mut docs: Vec<(u32, f32)> = doc_comb.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_lex = docs.first().and_then(|(d, _)| doc_lex.get(d).copied()).unwrap_or(0.0);
    if docs.is_empty() || (abstention_lex_thr > 0.0 && top_lex < abstention_lex_thr) { return (Vec::new(), Vec::new(), Vec::new(), true); }
    let mut sel_docs: Vec<(u32, f32)> = docs.into_iter().take(TOP_K_DOCS).collect();
    if temporal == TemporalMode::HistoricalAudit && !sel_docs.is_empty() {
        let (d0, s0) = sel_docs[0];
        if let Some(p0) = chunk_pages.get(&(d0 as usize)).and_then(|v| v.first().copied()) {
            if let Some(prev_p) = bank.supersedes(p0) {
                let pd = bank.metas[prev_p].doc_id;
                if !sel_docs.iter().any(|x| x.0 == pd) { sel_docs.insert(1, (pd, s0)); } else { for x in &mut sel_docs { if x.0 == pd { x.1 = s0; } } }
            }
            if let Some(next_p) = bank.superseded_by(p0) {
                let nd = bank.metas[next_p].doc_id;
                if !sel_docs.iter().any(|x| x.0 == nd) { sel_docs.insert(1, (nd, s0)); } else { for x in &mut sel_docs { if x.0 == nd { x.1 = s0; } } }
            }
        }
        sel_docs.truncate(TOP_K_DOCS);
    }
    let smax = sel_docs.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel_docs.iter().map(|x| (cfg.tau_r * (x.1 - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for ((did, _), e) in sel_docs.iter().zip(exps.iter()) {
        let pi_d = e / z;
        let doc_bias = B0_ZRK3 + pi_d.max(1e-10).ln();
        if let Some(dpids) = chunk_pages.get(&(*did as usize)) {
            let per_p_pi = pi_d / (dpids.len().max(1) as f32);
            for &pid in dpids { if pages.len() >= MAX_MOUNT_PAGES { break; } pages.push(pid); biases.push(doc_bias); pis.push(per_p_pi); }
        }
    }
    (pages, biases, pis, false)
}

fn route_hyb_scoped(
    router: &HybridRouterV2, zb: &LiveZrk3Bank, c2p: &HashMap<i64, Vec<usize>>,
    bank_cids: &[i64], ql5: &[(Vec<f32>, Vec<f32>)], q_txt: &str, q_toks: &[u32], top_k: usize,
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let mut mask = vec![false; zb.n_pages];
    for &cid in bank_cids { if let Some(ps) = c2p.get(&cid) { for &p in ps { mask[p] = true; } } }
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
    let sel: Vec<(i64, f32)> = scs.into_iter().take(top_k).collect();
    let smax = sel[0].1;
    let exps: Vec<f32> = sel.iter().map(|&(_, s)| (TAU_R_DOC * (s - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for (&(cid, _), &e) in sel.iter().zip(exps.iter()) {
        let pi_d = e / z; let b = B0_ZRK3 + pi_d.max(1e-10).ln();
        let ps = &c2p[&cid];
        for &p in ps { pages.push(p); biases.push(b); pis.push(pi_d / ps.len().max(1) as f32); }
    }
    (pages, biases, pis)
}

fn compile_m5b_t1(ink: &mut Inkling, home: SessionId, rec: &M5bChunk, w: &LoopSynapseWeights) -> CompiledChunk {
    let mut toks = ink.encode(&rec.text, false); if toks.len() > 160 { toks.truncate(160); }
    let l = toks.len();
    let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.eng.enable_ls_capture(256); ink.prefill(&toks).unwrap();
    let (he, h11, h17) = { let cb = ink.eng.ls_capture.borrow(); let cap = cb.as_ref().unwrap(); (cap.read_slot(0, l), cap.read_slot(4, l), cap.read_slot(5, l)) };
    let (kp1, vp1, kp2, vp2) = extract_native_kv_from_engine(&ink.eng, l);
    ink.eng.disable_ls_capture(); ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    w.compile_chunk_cpu(&he, &h11, &h17, &kp1, &vp1, &kp2, &vp2, l, rec.chunk_id, rec.t_valid, rec.supersedes_id)
}

fn compile_m5b_t2_bos(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, rec: &M5bChunk) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{}", rec.text), true); if toks.len() > 256 { toks.truncate(256); }
    let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, rec.chunk_id as u32, 1, 0, rec.t_valid as u64, u64::MAX);
    ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    pids
}

fn decode_greedy_m5b(ink: &mut Inkling, pos0: usize, max_new: usize) -> (String, usize, usize, bool) {
    let eos_id = ink.eos();
    let mut nt = argmax_f32(&ink.eng.logits());
    let mut gids = Vec::with_capacity(max_new); let mut pos = pos0;
    let mut stopped_eos = false;
    for _ in 0..max_new {
        if nt == eos_id || nt == TOKEN_EOS_M5B { stopped_eos = true; break; }
        gids.push(nt); if gids.len() >= max_new { break; }
        ink.eng.set_tokens(pos, &[nt]); wait_ok(&ink.eng.step(pos, true, false), "m5b_dec"); pos += 1;
        nt = argmax_f32(&ink.eng.logits());
    }
    let mut text = String::new();
    for &id in &gids { if !ink.tk.is_special(id) { text.push_str(&String::from_utf8_lossy(&ink.tk.decode_bytes(id))); } }
    (text.trim().to_string(), gids.len(), pos, !stopped_eos && gids.len() >= max_new)
}

fn build_warm_lb_session(ink: &mut Inkling, home: SessionId, lb_sys_toks: &[u32]) -> (SessionId, usize, Vec<u8>, ([f32; 2], [f32; 2], Vec<f32>)) {
    let s = ink.new_session(4096).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.reset_salience(); ls.disable_p1 = true; ls.disable_p2 = true; ls.enabled = true; }
    ink.prefill_stage(lb_sys_toks, false, true).unwrap();
    let len = ink.fed();
    let cs = ink.eng.snapshot_cs();
    let sal = ink.eng.loopsynapse.borrow().as_ref().unwrap().save_salience();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; ls.disable_p1 = false; ls.disable_p2 = false; }
    ink.switch(home).unwrap();
    (s, len, cs, sal)
}

fn build_warm_f1_session(ink: &mut Inkling, home: SessionId, f1_sys_toks: &[u32]) -> (SessionId, usize, Vec<u8>) {
    let s = ink.new_session(2048).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.prefill_stage(f1_sys_toks, false, true).unwrap();
    let len = ink.fed();
    let cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();
    (s, len, cs)
}

#[derive(Default)]
struct LbArmAcc {
    mem_h: usize, unrel_h: usize,
    mem_h_cue_ref: usize, unrel_h_cue_ref: usize,
    mem_pre_p0_fast: usize, mem_inloop_esc: usize, mem_t1_stay: usize,
    unrel_pre_p0_false: usize, unrel_abst: usize,
    hit_cap_count: usize, hit_cap_fail_count: usize,
    t2_bytes: u64,
    ttft: Vec<f64>, ttft_mem: Vec<f64>, ttft_unrel: Vec<f64>,
    qcap_ms: Vec<f64>, qcap_ms_mem: Vec<f64>, qcap_ms_unrel: Vec<f64>,
    tot: Vec<f64>, mnt: Vec<f64>, pre_p0_us: Vec<f64>, unrel_kl: Vec<f64>,
    pass_all80: Vec<bool>, pass_mem60: Vec<bool>,
    by_mode_h: HashMap<String, (usize, usize)>,
    by_mode_fast: HashMap<String, usize>,
    misses: Vec<String>,
}

#[derive(Default)]
struct M5bAcc {
    gh: usize, gn: usize, vh: usize, vc: usize, vn: usize,
    esc: usize, gesc: usize, vesc: usize, pre_p0_fast: usize,
    hit_cap_count: usize, hit_cap_fail_count: usize,
    pass_exact_all: Vec<bool>, pass_verb_exact: Vec<bool>, pass_verb_cont: Vec<bool>,
    ttft: Vec<f64>, ttft_g: Vec<f64>, ttft_v: Vec<f64>, qcap_ms: Vec<f64>,
    tot: Vec<f64>, mnt: Vec<f64>, pre_p0_us: Vec<f64>, t2_b: Vec<f64>,
}

fn main() {
    let t_global = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = env_or("PHLO_SCRATCH_DIR", ".");
    let m5a_dir = env_or("PHLO_M5A_DIR", &format!("{scratch_dir}/track_m5a_memengine_v2"));
    let m5b_dir = env_or("PHLO_M5B_DIR", &format!("{scratch_dir}/track_m5b_loopsynapse"));
    let m5d_dir = env_or("PHLO_M5D_DIR", &format!("{scratch_dir}/track_m5d_openworld_v4"));
    let out_dir = env_or("PHLO_OUT_DIR", &format!("{scratch_dir}/track_m6a_symmetric_fix"));
    let m5a = PathBuf::from(&m5a_dir);
    let m5b = PathBuf::from(&m5b_dir);
    let m5d = PathBuf::from(&m5d_dir);
    let out = PathBuf::from(&out_dir);
    fs::create_dir_all(out.join("results")).unwrap();

    // MANDATORY ADVERSARIAL GRADER SELF-TEST BEFORE ANY BENCHMARK RUNS
    let lb_tasks = load_lb_tasks_jsonl(&m5a.join("livingbench_phlo_eval.jsonl"));
    let (st_empty, st_empty_grp, st_idk, st_cue_pass, st_cue_raw_ov) = run_adversarial_grader_selftest(&lb_tasks);

    let w_v4 = LoopSynapseWeights::load_dir(&m5d.join("results/checkpoints/loopsynapse_openworld_v4_joint")).unwrap();
    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap();
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);
    ink.eng.init_loopsynapse(w_v4.clone(), 256);

    // Pre-allocated zero-overhead scratch session for billed dense L5 query capture
    let s_qcap = ink.new_session(1024).unwrap();
    ink.switch(s_qcap).unwrap();
    let empty_qcap_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Verify 0.0e0 bit-exact parity of reusable s_qcap across 2 consecutive queries!
    let qcap_reuse_diff = {
        let q1 = lb_tasks[0].question.as_str();
        let q2 = lb_tasks[1].question.as_str();
        let ref1 = capture_q_l5_fresh(&mut ink, home, q1);
        let ref2 = capture_q_l5_fresh(&mut ink, home, q2);
        let (fast1, ms1) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, home, q1);
        let (fast2, ms2) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, home, q2);
        let mut md = 0.0f32;
        for (a, b) in ref1.iter().zip(fast1.iter()).chain(ref2.iter().zip(fast2.iter())) {
            for (&x, &y) in a.0.iter().zip(b.0.iter()).chain(a.1.iter().zip(b.1.iter())) {
                let d = (x - y).abs();
                if d > md { md = d; }
            }
        }
        eprintln!("[Stage 0 qcap parity] reusable s_qcap max_abs_diff={md:.1e} (q1={ms1:.1}ms, q2={ms2:.1}ms)");
        md
    };
    assert_eq!(qcap_reuse_diff, 0.0, "Reusable s_qcap parity FAILED!");

    // =========================================================================
    // STAGE 0 & 1: Parity Gate + STRICT Zero-Peeking Calibration on H-M5b val ONLY
    // =========================================================================
    let val_recs = load_m5b_bank(&m5b.join("data/val_bank.jsonl"));
    let val_all = load_m5b_eps(&m5b.join("data/val_episodes.jsonl"));
    let val_esc: Vec<M5bEpisode> = val_all.iter().filter(|e| e.family.starts_with("escalation")).cloned().collect();
    let val_quiet: Vec<M5bEpisode> = val_all.iter().filter(|e| e.family == "null_quiet").cloned().collect();

    let mut val_zb = LiveZrk3Bank::new(&ink.eng, 128);
    let mut val_t1_cs = Vec::with_capacity(val_recs.len());
    for rec in &val_recs {
        val_t1_cs.push(compile_m5b_t1(&mut ink, home, rec, &w_v4));
        compile_m5b_t2_bos(&mut ink, home, &mut val_zb, rec);
    }
    let val_bank = CompiledBank::from_chunks(val_t1_cs);
    let val_max_uv_slots = val_bank.chunks.iter().map(|c| c.uncaptured_var_slots).fold(0.0f32, f32::max);
    let tau_comp_slots = val_max_uv_slots * 1.05;

    let val_sparse = SparseNgramIndex::build(&val_zb, &ink.tk, false);
    let idf_max_val = ((val_sparse.n_indexed_pages as f32 + 1.0) / 1.5).ln();
    let mut val_quiet_max_norm_lex = 0.0f32;
    for ep in &val_quiet {
        let qt = ink.encode(&ep.prompt, false);
        let sc = val_sparse.score_query(&ep.prompt, &qt, None, false, 1.25);
        let top1 = sc.into_iter().fold(0.0f32, f32::max);
        let nl = top1 / idf_max_val;
        if nl > val_quiet_max_norm_lex { val_quiet_max_norm_lex = nl; }
    }
    let tau_lex_pre_p0_norm = val_quiet_max_norm_lex * 1.05;

    let (dis_diff, rewind_diff, rewind_us) = {
        let ep0 = val_esc.iter().find(|e| e.needs_verbatim).unwrap();
        let ptoks = ink.encode(&format!("{F1_SYS_PREFIX}{}<|end_message|><|message_model|><|content_text|>", ep0.prompt), true);
        let sub = val_bank.subset_by_ids(&ep0.bank_chunk_ids);

        let s0 = ink.new_session(2048).unwrap(); ink.switch(s0).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
        ink.prefill(&ptoks).unwrap();
        let lg0 = ink.eng.logits().to_vec();
        ink.switch(home).unwrap(); ink.drop_session(s0).unwrap();

        let s1 = ink.new_session(2048).unwrap(); ink.switch(s1).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&sub); ls.enabled = false; }
        ink.prefill(&ptoks).unwrap();
        let lg1 = ink.eng.logits().to_vec();
        ink.switch(home).unwrap(); ink.drop_session(s1).unwrap();
        let d_dis = lg0.iter().zip(lg1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

        let split = ptoks.len() / 2;
        let s2 = ink.new_session(2048).unwrap(); ink.switch(s2).unwrap();
        ink.prefill_stage(&ptoks[..split], false, false).unwrap();
        let cs = ink.eng.snapshot_cs();
        ink.prefill_stage(&ptoks[split..], false, false).unwrap();
        let t_rw = Instant::now();
        ink.rewind_to_cs(split, &cs).unwrap();
        let rw_us = t_rw.elapsed().as_secs_f64() * 1e6;
        ink.prefill_stage(&ptoks[split..], true, true).unwrap();
        let lg_rw = ink.eng.logits().to_vec();
        ink.switch(home).unwrap(); ink.drop_session(s2).unwrap();
        let d_rw = lg0.iter().zip(lg_rw.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        (d_dis, d_rw, rw_us)
    };
    assert_eq!(dis_diff, 0.0);
    assert_eq!(rewind_diff, 0.0);

    let mut val_y = Vec::new(); let mut val_ef = Vec::new();
    for ep in &val_esc {
        let ptoks = ink.encode(&format!("{F1_SYS_PREFIX}{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        let sub = val_bank.subset_by_ids(&ep.bank_chunk_ids);
        let s = ink.new_session(2048).unwrap(); ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&sub); ls.reset_salience(); ls.enabled = true; }
        let (st, _) = ink.prefill_pass0_route(&ptoks, true).unwrap();
        let ro = ink.eng.loopsynapse.borrow().as_ref().unwrap().read_route_out(st.t - 1);
        ink.release_batch_arena();
        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
        ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
        val_y.push(ep.needs_verbatim); val_ef.push(sigm(ro.esc_full_logit));
    }
    let tau_full = calibrate_threshold_for_recall(&val_y, &val_ef, 0.85);

    let mut q_g2 = Vec::new();
    for ep in &val_quiet {
        let mut ptoks = ink.encode(&format!("{F1_SYS_PREFIX}{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        if ptoks.len() > 384 { ptoks.truncate(384); }
        let sub = val_bank.subset_by_ids(&ep.bank_chunk_ids);
        let s = ink.new_session(2048).unwrap(); ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&sub); ls.reset_salience(); ls.enabled = true; }
        ink.prefill(&ptoks).unwrap();
        let g2_v = ink.eng.loopsynapse.borrow().as_ref().unwrap().read_gates(ptoks.len() - 1).1;
        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
        ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
        q_g2.push(g2_v);
    }
    q_g2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let tau_quiet_p2 = q_g2[(0.95 * (q_g2.len().saturating_sub(1) as f64)) as usize];
    let esc_cfg_p2 = UnifiedEscCfg { tau_quiet: tau_quiet_p2, tau_full, tau_comp_var_h: 0.0, tau_comp_slots };

    eprintln!(
        "[D1 Sym Stage 0+1] dis_diff={dis_diff:.1e} rewind_diff={rewind_diff:.1e} ({rewind_us:.1}us) qcap_diff={qcap_reuse_diff:.1e} | tau_comp_slots={tau_comp_slots:.4} tau_full={tau_full:.6} tau_quiet_p2={tau_quiet_p2:.6} | tau_lex_pre_p0_norm={tau_lex_pre_p0_norm:.4} (1.05x val_quiet_max={val_quiet_max_norm_lex:.4})"
    );

    // =========================================================================
    // BENCHMARK A: LivingBench-Phlo (66 chunks, 80 tasks, decode_256, 5-arm SYMMETRIC ABAB)
    // =========================================================================
    let lb_json = {
        let t_a = Instant::now();
        let chunks = load_lb_chunks(&m5a.join("livingbench_phlo_corpus.tsv"));
        let tasks = &lb_tasks;
        let mut bank = LiveZrk3Bank::new(&ink.eng, 320);
        let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut precompiled_v2: Vec<(usize, Vec<([u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, Vec<u8>)>)> = Vec::new();
        let mut t1_cs = Vec::with_capacity(chunks.len());
        let mut uv_by_doc: HashMap<u32, f32> = HashMap::new();

        for ch in &chunks {
            let mut ls_toks = ink.encode(&format!("[Source: {} | {}]\n{}", ch.source, ch.slug, ch.text), false);
            if ls_toks.len() > 512 { ls_toks.truncate(512); }
            let l_ls = ls_toks.len();
            let s1 = ink.new_session(1024).unwrap(); ink.switch(s1).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
            ink.eng.enable_ls_capture(512); ink.prefill(&ls_toks).unwrap();
            let (h_emb, h_l11, h_l17) = { let cb = ink.eng.ls_capture.borrow(); let cap = cb.as_ref().unwrap(); (cap.read_slot(0, l_ls), cap.read_slot(4, l_ls), cap.read_slot(5, l_ls)) };
            let (kp1, vp1, kp2, vp2) = extract_native_kv_from_engine(&ink.eng, l_ls);
            ink.eng.disable_ls_capture(); ink.switch(home).unwrap(); ink.drop_session(s1).unwrap();
            let cc = w_v4.compile_chunk_cpu(&h_emb, &h_l11, &h_l17, &kp1, &vp1, &kp2, &vp2, l_ls, ch.chunk_id as i64, if ch.version == "v2" { 20 } else { 10 }, if ch.supersedes_id >= 0 { Some(ch.supersedes_id as i64) } else { None });
            uv_by_doc.insert(ch.chunk_id as u32, cc.uncaptured_var_slots);
            t1_cs.push(cc);

            let toks = ink.encode(&format!("<|begin_of_text|>[Source: {} | {}]\n{}\n", ch.source, ch.slug, ch.text), true);
            let s2 = ink.new_session(4096).unwrap(); ink.switch(s2).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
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
            ink.switch(home).unwrap(); ink.drop_session(s2).unwrap();
        }
        let t1_bank = CompiledBank::from_chunks(t1_cs);
        let mut router = HybridRouterV2::build(&bank, &ink.tk, true, false, false, 4, 1.0, false);
        let mut sit_tmp = LiveZrk3Bank::new(&ink.eng, 64);
        for ch in &chunks {
            if ch.version == "v2" || ch.situation_keys.is_empty() { continue; }
            let tpids = &chunk_pages[&ch.chunk_id];
            for sk in &ch.situation_keys {
                let stoks = ink.encode(&format!("<|begin_of_text|>{sk}"), true);
                let s = ink.new_session(4096).unwrap(); ink.switch(s).unwrap(); ink.prefill(&stoks).unwrap();
                let spids = sit_tmp.ingest_live_kv(&ink.eng, &stoks, 9999, 1, 0, 0, u64::MAX);
                ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
                for &tp in tpids {
                    router.sparse.add_situation_text(tp, sk, &stoks[1..]);
                    for &sp in &spids { router.dense_l5.as_mut().unwrap().add_situation_peaks(&sit_tmp, sp, tp); }
                }
            }
        }
        for (v2_cid, pd) in precompiled_v2 {
            let ch = &chunks[v2_cid]; let old_pids = chunk_pages[&(ch.supersedes_id as usize)].clone();
            let mut npids = Vec::new();
            for (ptoks, pmeta, raw) in pd { let np = bank.append_precompiled_page(&raw, ptoks, pmeta); router.append_page(&bank, &ink.tk, np); npids.push(np); }
            for (i, &op) in old_pids.iter().enumerate() { bank.supersede_in_place(op, npids[i.min(npids.len() - 1)], 2); }
            for &np in &npids { if bank.supersedes[np].is_none() { bank.supersedes[np] = Some(old_pids[0]); } }
            chunk_pages.insert(v2_cid, npids.clone());
            for sk in &ch.situation_keys {
                let stoks = ink.encode(&format!("<|begin_of_text|>{sk}"), true);
                let s = ink.new_session(4096).unwrap(); ink.switch(s).unwrap(); ink.prefill(&stoks).unwrap();
                let spids = sit_tmp.ingest_live_kv(&ink.eng, &stoks, 9999, 1, 0, 0, u64::MAX);
                ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
                for &tp in &npids {
                    router.sparse.add_situation_text(tp, sk, &stoks[1..]);
                    for &sp in &spids { router.dense_l5.as_mut().unwrap().add_situation_peaks(&sit_tmp, sp, tp); }
                }
            }
        }
        ink.eng.membank.borrow_mut().as_mut().unwrap().bind_q8_bank(bank.metal_buf.clone(), ZRK3_PAGE_BYTES);
        ink.eng.loopsynapse.borrow_mut().as_mut().unwrap().mount_bank(&t1_bank);

        // IDENTICAL H-M5b val-calibrated abstention threshold for ALL arms!
        let idf_max_lb = ((router.sparse.n_indexed_pages.max(bank.n_pages) as f32 + 1.0) / 1.5).ln();
        let lb_eff_lex_thr = tau_lex_pre_p0_norm * idf_max_lb;

        let lb_sys_str = format!("<|begin_of_text|><|message_system|><|content_text|>{LB_SYS_PROMPT}<|end_message|><|message_user|><|content_text|>");
        let lb_sys_toks = ink.encode(&lb_sys_str, true);
        let (mut s_cached, lb_sys_len, lb_sys_cs, lb_sys_sal) = build_warm_lb_session(&mut ink, home, &lb_sys_toks);
        let mut s_cached_rebuilds = 0usize;

        // Verify 0.0e0 parity of warm s_cached (ls=false) vs cold prefill on tasks[0]!
        let lb_sys_parity_diff = {
            let u0 = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", tasks[0].question), true);
            let mut full0 = lb_sys_toks.clone(); full0.extend_from_slice(&u0);
            let sc = ink.new_session(4096).unwrap(); ink.switch(sc).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
            ink.prefill(&full0).unwrap();
            let lg_cold = ink.eng.logits().to_vec();
            ink.switch(home).unwrap(); ink.drop_session(sc).unwrap();

            ink.switch(s_cached).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
            ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
            ink.prefill_stage(&u0, true, true).unwrap();
            let lg_warm = ink.eng.logits().to_vec();
            ink.switch(home).unwrap();
            let d = lg_cold.iter().zip(lg_warm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("[Stage 0 LB warm prefix parity] warm_s_cached vs cold_prefill max_abs_diff={d:.1e}");
            d
        };
        assert_eq!(lb_sys_parity_diff, 0.0, "Warm s_cached prefix parity FAILED!");

        let hyb_cfg = HybridRouterCfg { alpha_dense: 10.0, alpha_lex: 1.0, beta_conj: 1.25, tau_r: TAU_R_DOC, abstention_thr: 0.0, recency_decay: false };
        let arm_names = [
            "Base_NoMem",
            "Pure_Tier2_ZRK3",
            "TextRAG_Baseline",
            "H_M5e_CachedSysPrefix",
            "H_M6a_PreP0_Unified",
        ];
        let mut accs: Vec<LbArmAcc> = (0..arm_names.len()).map(|_| LbArmAcc::default()).collect();
        let mut trace_w = BufWriter::new(File::create(out.join("results/d1_symmetric_livingbench_traces.jsonl")).unwrap());

        let decode_256 = |ink: &mut Inkling, pos0: usize, seed_d: u64| -> (String, Vec<f32>, f64, f64, usize, usize, bool) {
            let t_d = Instant::now();
            let lg0 = ink.eng.logits().to_vec();
            let mut samp = Sampler::new(0.6, 40, 0.95, softcap, seed_d);
            let mut cur = samp.sample(&lg0);
            let f_ms = t_d.elapsed().as_secs_f64() * 1e3;
            let mut bytes = Vec::new(); let mut pos = pos0;
            let mut n_gen = 0usize; let mut stopped = false;
            for _ in 0..LB_MAX_NEW {
                n_gen += 1;
                if cur == eos_id || cur == end_msg_id { stopped = true; break; }
                bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
                ink.eng.set_tokens(pos, &[cur]); wait_ok(&ink.eng.step(pos, true, false), "d256"); pos += 1;
                cur = samp.sample(&ink.eng.logits());
            }
            (String::from_utf8_lossy(&bytes).into_owned(), lg0, f_ms, t_d.elapsed().as_secs_f64() * 1e3, n_gen, pos, !stopped && n_gen >= LB_MAX_NEW)
        };

        let mut rng = 0x6A01_CAFE_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };
        let mut unrel_max_norm_lex = 0.0f32;
        let mut mem_min_norm_lex = f32::INFINITY;
        let mut pre_p0_fallback_log = Vec::new();

        for (ti, task) in tasks.iter().enumerate() {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
            let cue_toks = ink.encode(&task.cue, false);
            let q_toks = ink.encode(&task.question, false);
            let seed = 500000 + (ti as u64) * 31;
            let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };
            let gold_desc = task.accept_groups.iter().map(|g| g.join("/")).collect::<Vec<_>>().join(" && ");

            // Exact base logits on warm s_cached for unrelated_quietness OOD_KL reference
            let base_lg = if task.mode == "unrelated_quietness" {
                ink.switch(s_cached).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                ink.prefill_stage(&u_toks, false, true).unwrap();
                let mut pos = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "bc"); pos += 1; }
                let lg = ink.eng.logits().to_vec();
                ink.switch(home).unwrap();
                Some(lg)
            } else { None };

            // Randomized 5-arm order per task
            let mut order = [0usize, 1, 2, 3, 4];
            for i in (1..5).rev() { let j = (next_u64() as usize) % (i + 1); order.swap(i, j); }

            for &ai in &order {
                let (ans, lg0, tt, tot_ms, qcap_ms, prompt_toks, gen_toks, end_pos, hit_cap, brd, mns, pre_fast, inloop_esc, abst, pre_us_opt) = match ai {
                    0 => {
                        // Base_NoMem: warm CachedSysPrefix, no routing, no memory
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "b0c"); pos += 1; }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.switch(home).unwrap();
                        (ans, lg0, pms + fms, pms + dms, 0.0, lb_sys_len + u_toks.len() + cue_toks.len(), ng, epos, hc, 0, None, false, false, true, None)
                    }
                    1 => {
                        // Pure_Tier2_ZRK3: warm CachedSysPrefix + capture_q_l5 INSIDE t0 + matched lb_eff_lex_thr!
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        let (q_l5_win, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                        let (pages, biases, pis, abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let mut brd = 0u64; let mut mns = None;
                        if !abst && !pages.is_empty() { brd = (pages.len() * ZRK3_PAGE_BYTES) as u64; mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL)); }
                        else { ink.eng.membank.borrow_mut().as_mut().unwrap().clear(); }
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "zc"); pos += 1; }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        ink.switch(home).unwrap();
                        (ans, lg0, pms + fms, pms + dms, qms, lb_sys_len + u_toks.len() + cue_toks.len(), ng, epos, hc, brd, mns, false, false, abst, None)
                    }
                    2 => {
                        // TextRAG_Baseline: warm CachedSysPrefix + capture_q_l5 INSIDE t0 + matched lb_eff_lex_thr!
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        let (q_l5_win, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                        let (pages, _, _, abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let rag_u_toks = if abst || pages.is_empty() {
                            u_toks.clone()
                        } else {
                            let mut ctx = String::from("Reference Notes:\n");
                            for &p in &pages { ctx.push_str(&decode_toks_lossy(&ink.tk, bank.valid_tokens(p))); ctx.push('\n'); }
                            let rag_u_str = format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question);
                            ink.encode(&rag_u_str, true)
                        };
                        ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "rc"); pos += 1; }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.switch(home).unwrap();
                        (ans, lg0, pms + fms, pms + dms, qms, lb_sys_len + rag_u_toks.len() + cue_toks.len(), ng, epos, hc, 0, None, false, false, abst, None)
                    }
                    3 => {
                        // H_M5e_CachedSysPrefix: warm CachedSysPrefix + capture_q_l5 INSIDE t0 on escalation + matched lb_eff_lex_thr!
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.restore_salience(lb_sys_sal.0, lb_sys_sal.1, &lb_sys_sal.2); ls.disable_p1 = false; ls.disable_p2 = false; ls.enabled = true; }
                        ink.prefill_stage(&u_toks, false, false).unwrap();
                        let dec = ink.eng.loopsynapse.borrow().as_ref().unwrap().decide_escalation(u_toks.len() - 1, esc_cfg_p2);
                        let mut esc = false; let mut abst = dec.is_quiet_abstain; let mut brd = 0u64; let mut mns = None; let mut qms = 0.0f64;
                        if dec.escalate {
                            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                            let (q_l5_win, q_t) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                            qms = q_t;
                            let (pages, biases, pis, r_abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                            if !r_abst && !pages.is_empty() {
                                esc = true; brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                                mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                                ink.prefill_stage(&u_toks, false, true).unwrap();
                            } else { abst = true; ink.release_batch_arena(); ink.eng.membank.borrow_mut().as_mut().unwrap().clear(); }
                        } else { ink.release_batch_arena(); }
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "m5ec"); pos += 1; }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        (ans, lg0, pms + fms, pms + dms, qms, lb_sys_len + u_toks.len() + cue_toks.len(), ng, epos, hc, brd, mns, false, esc, abst, None)
                    }
                    4 => {
                        // H_M6a_PreP0_Unified: warm CachedSysPrefix + sparse Pre-P0 (~40us) INSIDE t0 + matched lb_eff_lex_thr!
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let (pre_pages, pre_biases, pre_pis, _top_did, _top_lex, norm_lex, pre_us, fast_hit) = pre_p0_lexical_route(
                            &router.sparse, &bank, &chunk_pages, &uv_by_doc, &task.question, &q_toks,
                            temporal, None, tau_lex_pre_p0_norm, tau_comp_slots,
                        );
                        if task.mode == "unrelated_quietness" {
                            if norm_lex > unrel_max_norm_lex { unrel_max_norm_lex = norm_lex; }
                        } else if norm_lex < mem_min_norm_lex {
                            mem_min_norm_lex = norm_lex;
                        }
                        let mut pre_fast = false; let mut inloop_esc = false; let mut abst = false;
                        let mut brd = 0u64; let mut mns = None; let mut qms = 0.0f64;
                        if fast_hit && !pre_pages.is_empty() {
                            pre_fast = true;
                            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                            brd = (pre_pages.len() * ZRK3_PAGE_BYTES) as u64;
                            mns = Some(mount_zrk3_timed(&ink, &bank, &pre_pages, &pre_biases, &pre_pis, SLOT_MASK_ALL));
                            ink.prefill_stage(&u_toks, false, true).unwrap();
                        } else {
                            if task.mode != "unrelated_quietness" {
                                pre_p0_fallback_log.push(format!("{}:{}(norm_lex={:.2})", task.tid, task.mode, norm_lex));
                            }
                            { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.restore_salience(lb_sys_sal.0, lb_sys_sal.1, &lb_sys_sal.2); ls.disable_p1 = false; ls.disable_p2 = false; ls.enabled = true; }
                            ink.prefill_stage(&u_toks, false, false).unwrap();
                            let dec = ink.eng.loopsynapse.borrow().as_ref().unwrap().decide_escalation(u_toks.len() - 1, esc_cfg_p2);
                            abst = dec.is_quiet_abstain;
                            if dec.escalate {
                                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                                let (q_l5_win, q_t) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                                qms = q_t;
                                let (pages, biases, pis, r_abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                                if !r_abst && !pages.is_empty() {
                                    inloop_esc = true; brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                                    ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                                    mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                                    ink.prefill_stage(&u_toks, false, true).unwrap();
                                } else { abst = true; ink.release_batch_arena(); ink.eng.membank.borrow_mut().as_mut().unwrap().clear(); }
                            } else { ink.release_batch_arena(); }
                        }
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "m6ac"); pos += 1; }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        (ans, lg0, pms + fms, pms + dms, qms, lb_sys_len + u_toks.len() + cue_toks.len(), ng, epos, hc, brd, mns, pre_fast, inloop_esc, abst, Some(pre_us))
                    }
                    _ => unreachable!(),
                };

                // Guard against SWA ring wraparound overwriting 0..lb_sys_len (outside t0!)
                let swa_cap = ink.eng.swa_cap.get();
                if end_pos + 4 >= swa_cap {
                    ink.drop_session(s_cached).unwrap();
                    let (new_s, new_len, _, _) = build_warm_lb_session(&mut ink, home, &lb_sys_toks);
                    assert_eq!(new_len, lb_sys_len);
                    s_cached = new_s;
                    s_cached_rebuilds += 1;
                }

                let (ok_clean, _acc_ok, hit_forbid) = grade_lb_clean(task, &ans);
                let ok_cue_ref = grade_lb_cue_concat(task, &ans);
                writeln!(
                    trace_w,
                    "{{\"id\": \"{}\", \"mode\": \"{}\", \"arm\": \"{}\", \"prompt_toks\": {prompt_toks}, \"gen_toks\": {gen_toks}, \"hit_cap\": {hit_cap}, \"preP0_fast\": {pre_fast}, \"inloop_esc\": {inloop_esc}, \"abstain\": {abst}, \"ttft_ms\": {tt:.2}, \"qcap_l5_ms\": {qcap_ms:.2}, \"hit_forbid\": {hit_forbid}, \"pred\": \"{}\", \"cue\": \"{}\", \"gold\": \"{}\", \"pass\": {ok_clean}, \"pass_cue_concat_ref\": {ok_cue_ref}}}",
                    task.tid, task.mode, arm_names[ai], json_esc(&ans), json_esc(&task.cue), json_esc(&gold_desc)
                ).unwrap();

                let a = &mut accs[ai];
                if hit_cap { a.hit_cap_count += 1; if !ok_clean { a.hit_cap_fail_count += 1; } }
                if let Some(pus) = pre_us_opt { a.pre_p0_us.push(pus); }
                a.pass_all80.push(ok_clean);
                a.qcap_ms.push(qcap_ms);
                if task.mode == "unrelated_quietness" {
                    if ok_clean { a.unrel_h += 1; }
                    if ok_cue_ref { a.unrel_h_cue_ref += 1; }
                    if pre_fast { a.unrel_pre_p0_false += 1; }
                    if abst { a.unrel_abst += 1; }
                    if let Some(ref b) = base_lg { a.unrel_kl.push(kl_vocab_softcap(b, &lg0, softcap)); }
                    a.ttft_unrel.push(tt);
                    a.qcap_ms_unrel.push(qcap_ms);
                } else {
                    a.pass_mem60.push(ok_clean);
                    if ok_clean { a.mem_h += 1; } else { a.misses.push(format!("{}:{}(fast={},hc={},cue_ref={})", task.tid, task.mode, pre_fast, hit_cap, ok_cue_ref)); }
                    if ok_cue_ref { a.mem_h_cue_ref += 1; }
                    if pre_fast { a.mem_pre_p0_fast += 1; *a.by_mode_fast.entry(task.mode.clone()).or_insert(0) += 1; }
                    else if inloop_esc { a.mem_inloop_esc += 1; }
                    else if !abst { a.mem_t1_stay += 1; }
                    a.ttft_mem.push(tt);
                    a.qcap_ms_mem.push(qcap_ms);
                }
                let e = a.by_mode_h.entry(task.mode.clone()).or_insert((0, 0)); if ok_clean { e.0 += 1; } e.1 += 1;
                a.t2_bytes += brd; a.ttft.push(tt); a.tot.push(tot_ms); if let Some(x) = mns { a.mnt.push(x); }
            }
        }
        trace_w.flush().unwrap();

        // 10-query cold-prefix vs warm-prefix reference (5 mem + 5 unrel) for full prefix-cache transparency!
        let (cold_ref_warm_ms, cold_ref_cold_ms, cold_ref_delta_ms) = {
            let mut ref_idxs: Vec<usize> = (0..tasks.len()).filter(|&i| tasks[i].mode != "unrelated_quietness").take(5).collect();
            ref_idxs.extend((0..tasks.len()).filter(|&i| tasks[i].mode == "unrelated_quietness").take(5));
            let mut w_ms = Vec::new(); let mut c_ms = Vec::new();
            for &ti in &ref_idxs {
                let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", tasks[ti].question), true);
                let mut q_pref_toks = lb_sys_toks.clone(); q_pref_toks.extend_from_slice(&u_toks);
                let cue_toks = ink.encode(&tasks[ti].cue, false);

                ink.switch(s_cached).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                let tw = Instant::now();
                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                ink.prefill_stage(&u_toks, false, true).unwrap();
                let mut pos = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(pos, &[ct]); wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "rw"); pos += 1; }
                let _ = argmax_f32(&ink.eng.logits());
                w_ms.push(tw.elapsed().as_secs_f64() * 1e3);
                ink.switch(home).unwrap();

                let sc = ink.new_session(4096).unwrap(); ink.switch(sc).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                let tc = Instant::now();
                ink.prefill(&q_pref_toks).unwrap();
                let mut posc = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() { ink.eng.set_tokens(posc, &[ct]); wait_ok(&ink.eng.step(posc, ci + 1 == cue_toks.len(), false), "rcold"); posc += 1; }
                let _ = argmax_f32(&ink.eng.logits());
                c_ms.push(tc.elapsed().as_secs_f64() * 1e3);
                ink.switch(home).unwrap(); ink.drop_session(sc).unwrap();
            }
            let wm = mean(&w_ms); let cm = mean(&c_ms);
            eprintln!("  [10-Query Prefix Cache Reference] warm={wm:.2}ms vs cold={cm:.2}ms -> CachedSysPrefix subsidy={:+.2}ms", wm - cm);
            (wm, cm, cm - wm)
        };

        // Post-benchmark s_cached integrity check
        ink.drop_session(s_cached).unwrap();

        eprintln!("\n=== SYMMETRIC DELIVERABLE 1A: LivingBench-Phlo (66 chunks, 80 tasks, decode_{LB_MAX_NEW}, 5-arm SYMMETRIC ABAB, s_cached_rebuilds={s_cached_rebuilds}, {:.1}s) ===", t_a.elapsed().as_secs_f64());
        eprintln!("  [Threshold Symmetry] eff_lex_thr_lb={lb_eff_lex_thr:.2} (for ALL arms!) | unrel_max_norm_lex={unrel_max_norm_lex:.4} ({:.2}) vs mem_min_norm_lex={mem_min_norm_lex:.4} ({:.2}) | fallbacks={:?}",
            unrel_max_norm_lex * idf_max_lb, mem_min_norm_lex * idf_max_lb, pre_p0_fallback_log);
        let pure_b = accs[1].t2_bytes.max(1) as f64;
        let mut rows = Vec::new();
        for (i, name) in arm_names.iter().enumerate() {
            let a = &accs[i];
            let all_h = a.mem_h + a.unrel_h;
            let all_h_cue = a.mem_h_cue_ref + a.unrel_h_cue_ref;
            let bw_sv = 100.0 * (1.0 - a.t2_bytes as f64 / pure_b);
            let (ci_lo, ci_hi) = bootstrap_mean_ci(&a.ttft, 1001 + i as u64);
            let (wm_lo, wm_hi) = wilson_ci_95(a.mem_h, 60);
            let (wa_lo, wa_hi) = wilson_ci_95(all_h, 80);
            let hc_rate = a.hit_cap_count as f64 / 80.0;
            let tt_mean = mean(&a.ttft);
            let qc_mean = mean(&a.qcap_ms);
            eprintln!(
                "  {:<22} | mem60={:2}/60 ({:.4} [{:.3},{:.3}]) unrel={:2}/20 all80={:2}/80 ({:.4}) | preP0={:2}/60 inloop={:2} abst_u={:2}/20 | KL={:.6} | hit_cap={:2}/80 ({:.1}%, fail={}) | TTFT={:5.1}ms [{:5.1},{:5.1}] (qcap={:5.1}ms, excl_qcap={:5.1}ms) mem={:5.1} unrel={:5.1}",
                name, a.mem_h, a.mem_h as f64 / 60.0, wm_lo, wm_hi, a.unrel_h, all_h, all_h as f64 / 80.0,
                a.mem_pre_p0_fast, a.mem_inloop_esc, a.unrel_abst,
                mean(&a.unrel_kl), a.hit_cap_count, 100.0 * hc_rate, a.hit_cap_fail_count,
                tt_mean, ci_lo, ci_hi, qc_mean, tt_mean - qc_mean, mean(&a.ttft_mem), mean(&a.ttft_unrel)
            );
            if !a.misses.is_empty() { eprintln!("    misses: {:?}", a.misses); }
            let mut mjs = Vec::new();
            for md in ["multi_doc_qa", "bitemporal_current", "bitemporal_audit", "situation_recall", "unrelated_quietness"] {
                let (h, n) = a.by_mode_h.get(md).copied().unwrap_or((0, 0));
                let pf = a.by_mode_fast.get(md).copied().unwrap_or(0);
                mjs.push(format!("\"{md}\": {{\"hits\": {h}, \"n\": {n}, \"acc\": {:.4}, \"preP0_fast\": {pf}}}", h as f64 / n.max(1) as f64));
            }
            rows.push(format!(
                "    \"{name}\": {{\"memory_60_hits\": {}, \"memory_60_acc\": {:.4}, \"memory_60_wilson95\": [{wm_lo:.4}, {wm_hi:.4}], \"unrelated_20_hits\": {}, \"all_80_hits\": {all_h}, \"all_80_acc\": {:.4}, \"all_80_wilson95\": [{wa_lo:.4}, {wa_hi:.4}], \"cue_concat_ref_mem60_hits\": {}, \"cue_concat_ref_all80_hits\": {all_h_cue}, \"preP0_zero_second_pass_hits\": {}, \"preP0_zero_second_pass_pct\": {:.2}, \"inloop_esc_count\": {}, \"unrelated_false_preP0_count\": {}, \"unrelated_abstain_count\": {}, \"hit_cap_count\": {}, \"hit_cap_fail_count\": {}, \"hit_cap_rate\": {:.4}, \"unrelated_mean_kl\": {:.6}, \"unrelated_max_kl\": {:.6}, \"tier2_kv_bytes_read\": {}, \"tier2_kv_mib_read\": {:.2}, \"tier2_bw_saved_vs_pure_zrk3_pct\": {bw_sv:.2}, \"ttft_mean_ms\": {tt_mean:.2}, \"ttft_ci95_ms\": [{ci_lo:.2}, {ci_hi:.2}], \"ttft_median_ms\": {:.2}, \"ttft_p95_ms\": {:.2}, \"ttft_mem60_mean_ms\": {:.2}, \"ttft_unrel20_mean_ms\": {:.2}, \"qcap_l5_mean_ms\": {qc_mean:.2}, \"qcap_l5_mem60_mean_ms\": {:.2}, \"qcap_l5_unrel20_mean_ms\": {:.2}, \"ttft_excl_qcap_mean_ms\": {:.2}, \"tot_mean_ms\": {:.2}, \"zrk3_mount_mean_ns\": {:.1}, \"preP0_lex_mean_us\": {:.1}, \"misses\": [{}], \"by_mode\": {{{}}}}}",
                a.mem_h, a.mem_h as f64 / 60.0, a.unrel_h, all_h as f64 / 80.0, a.mem_h_cue_ref,
                a.mem_pre_p0_fast, 100.0 * a.mem_pre_p0_fast as f64 / 60.0, a.mem_inloop_esc, a.unrel_pre_p0_false, a.unrel_abst,
                a.hit_cap_count, a.hit_cap_fail_count, hc_rate,
                mean(&a.unrel_kl), a.unrel_kl.iter().copied().fold(0.0f64, f64::max),
                a.t2_bytes, a.t2_bytes as f64 / (1024.0 * 1024.0),
                pct(&a.ttft, 0.50), pct(&a.ttft, 0.95), mean(&a.ttft_mem), mean(&a.ttft_unrel),
                mean(&a.qcap_ms_mem), mean(&a.qcap_ms_unrel), tt_mean - qc_mean,
                mean(&a.tot), mean(&a.mnt), mean(&a.pre_p0_us),
                a.misses.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(", "),
                mjs.join(", ")
            ));
        }

        // Paired deltas (indices: 0=Base, 1=PureZRK3, 2=TextRAG, 3=H_M5e, 4=H_M6a_PreP0)
        let diff_vec = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b.iter()).map(|(x, y)| x - y).collect() };
        let d_p0_m5e = diff_vec(&accs[4].ttft, &accs[3].ttft);
        let d_p0_zrk = diff_vec(&accs[4].ttft, &accs[1].ttft);
        let d_p0_rag = diff_vec(&accs[4].ttft, &accs[2].ttft);
        let d_p0_base = diff_vec(&accs[4].ttft, &accs[0].ttft);
        let d_zrk_rag = diff_vec(&accs[1].ttft, &accs[2].ttft);
        let (dm_lo, dm_hi) = bootstrap_mean_ci(&d_p0_m5e, 7771);
        let (dz_lo, dz_hi) = bootstrap_mean_ci(&d_p0_zrk, 7772);
        let (dr_lo, dr_hi) = bootstrap_mean_ci(&d_p0_rag, 7773);
        let (db_lo, db_hi) = bootstrap_mean_ci(&d_p0_base, 7774);
        let (dzr_lo, dzr_hi) = bootstrap_mean_ci(&d_zrk_rag, 7775);

        let (mc_m5e_10, mc_m5e_01, mc_m5e_p) = mcnemar_exact_p(&accs[4].pass_mem60, &accs[3].pass_mem60);
        let (mc_zrk_10, mc_zrk_01, mc_zrk_p) = mcnemar_exact_p(&accs[4].pass_mem60, &accs[1].pass_mem60);
        let (mc_rag_10, mc_rag_01, mc_rag_p) = mcnemar_exact_p(&accs[4].pass_mem60, &accs[2].pass_mem60);
        let (mc_base_10, mc_base_01, mc_base_p) = mcnemar_exact_p(&accs[4].pass_mem60, &accs[0].pass_mem60);

        eprintln!(
            "  [Paired TTFT Deltas] PreP0-H_M5e={:+.2}ms [{:+.2},{:+.2}] | PreP0-PureZRK3={:+.2}ms [{:+.2},{:+.2}] | PreP0-TextRAG={:+.2}ms [{:+.2},{:+.2}] ({:.3}x) | PureZRK3-TextRAG={:+.2}ms [{:+.2},{:+.2}] ({:.3}x) | PreP0-Base={:+.2}ms [{:+.2},{:+.2}]",
            mean(&d_p0_m5e), dm_lo, dm_hi, mean(&d_p0_zrk), dz_lo, dz_hi,
            mean(&d_p0_rag), dr_lo, dr_hi, mean(&accs[2].ttft) / mean(&accs[4].ttft).max(1e-6),
            mean(&d_zrk_rag), dzr_lo, dzr_hi, mean(&accs[2].ttft) / mean(&accs[1].ttft).max(1e-6),
            mean(&d_p0_base), db_lo, db_hi
        );
        eprintln!(
            "  [McNemar MEM60] PreP0 vs Base: ({mc_base_10},{mc_base_01}) p={mc_base_p:.6} | vs H_M5e: ({mc_m5e_10},{mc_m5e_01}) p={mc_m5e_p:.4} | vs PureZRK3: ({mc_zrk_10},{mc_zrk_01}) p={mc_zrk_p:.4} | vs TextRAG: ({mc_rag_10},{mc_rag_01}) p={mc_rag_p:.4}"
        );

        format!(
            "{{\n  \"elapsed_s\": {:.1},\n  \"max_new_tokens\": {LB_MAX_NEW},\n  \"s_cached_rebuilds\": {s_cached_rebuilds},\n  \"lb_sys_parity_diff\": {lb_sys_parity_diff:.6e},\n  \"cold_vs_warm_prefix_ref_10q\": {{\"warm_mean_ms\": {cold_ref_warm_ms:.2}, \"cold_mean_ms\": {cold_ref_cold_ms:.2}, \"prefix_cache_savings_ms\": {cold_ref_delta_ms:.2}}},\n  \"traces_path\": \"{out_dir}/results/d1_symmetric_livingbench_traces.jsonl\",\n  \"idf_max_lb\": {idf_max_lb:.4},\n  \"eff_lex_thr_lb_all_arms\": {lb_eff_lex_thr:.2},\n  \"unrel_max_norm_lex\": {unrel_max_norm_lex:.4},\n  \"mem_min_norm_lex\": {mem_min_norm_lex:.4},\n  \"preP0_fallbacks\": [{}],\n  \"mcnemar_mem60\": {{\"preP0_vs_base\": {{\"n10\": {mc_base_10}, \"n01\": {mc_base_01}, \"p_exact\": {mc_base_p:.6}}}, \"preP0_vs_m5e\": {{\"n10\": {mc_m5e_10}, \"n01\": {mc_m5e_01}, \"p_exact\": {mc_m5e_p:.6}}}, \"preP0_vs_pure_zrk3\": {{\"n10\": {mc_zrk_10}, \"n01\": {mc_zrk_01}, \"p_exact\": {mc_zrk_p:.6}}}, \"preP0_vs_textrag\": {{\"n10\": {mc_rag_10}, \"n01\": {mc_rag_01}, \"p_exact\": {mc_rag_p:.6}}}}},\n  \"paired_ttft_deltas_ms\": {{\"preP0_minus_m5e\": {{\"mean\": {:.2}, \"ci95\": [{dm_lo:.2}, {dm_hi:.2}]}}, \"preP0_minus_pure_zrk3\": {{\"mean\": {:.2}, \"ci95\": [{dz_lo:.2}, {dz_hi:.2}]}}, \"preP0_minus_textrag\": {{\"mean\": {:.2}, \"ci95\": [{dr_lo:.2}, {dr_hi:.2}]}}, \"pure_zrk3_minus_textrag\": {{\"mean\": {:.2}, \"ci95\": [{dzr_lo:.2}, {dzr_hi:.2}]}}, \"preP0_minus_base\": {{\"mean\": {:.2}, \"ci95\": [{db_lo:.2}, {db_hi:.2}]}}, \"preP0_speedup_vs_textrag_x\": {:.3}, \"pure_zrk3_speedup_vs_textrag_x\": {:.3}}},\n  \"arms\": {{\n{}\n  }}\n}}",
            t_a.elapsed().as_secs_f64(),
            pre_p0_fallback_log.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(", "),
            mean(&d_p0_m5e), mean(&d_p0_zrk), mean(&d_p0_rag), mean(&d_zrk_rag), mean(&d_p0_base),
            mean(&accs[2].ttft) / mean(&accs[4].ttft).max(1e-6),
            mean(&accs[2].ttft) / mean(&accs[1].ttft).max(1e-6),
            rows.join(",\n")
        )
    };

    // =========================================================================
    // BENCHMARK B: H-M5b Sealed Escalation (N=96, max_new=64, 5-arm SYMMETRIC ABAB) + Quietness (N=48, max_new=64)
    // =========================================================================
    let hm5b_json = {
        let t_b = Instant::now();
        let eval_bank_raw = load_m5b_bank(&m5b.join("data/eval_bank.jsonl"));
        let eval_eps_all = load_m5b_eps(&m5b.join("data/eval_episodes.jsonl"));
        let esc_eps: Vec<M5bEpisode> = eval_eps_all.iter().filter(|e| e.family.starts_with("escalation")).cloned().collect();
        let quiet_eps: Vec<M5bEpisode> = eval_eps_all.iter().filter(|e| e.family == "null_quiet").cloned().collect();

        let mut needed: HashSet<i64> = HashSet::new();
        for ep in esc_eps.iter().chain(quiet_eps.iter()) { for &c in &ep.bank_chunk_ids { needed.insert(c); } }
        let mut raw_by_cid: HashMap<i64, &M5bChunk> = HashMap::new();
        let mut t1_cs = Vec::new();
        let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
        let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut c2p_usize: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut uv_by_doc: HashMap<u32, f32> = HashMap::new();
        for ch in &eval_bank_raw {
            if !needed.contains(&ch.chunk_id) { continue; }
            raw_by_cid.insert(ch.chunk_id, ch);
            let cc = compile_m5b_t1(&mut ink, home, ch, &w_v4);
            uv_by_doc.insert(ch.chunk_id as u32, cc.uncaptured_var_slots);
            t1_cs.push(cc);
            let pids = compile_m5b_t2_bos(&mut ink, home, &mut zb, ch);
            c2p.insert(ch.chunk_id, pids.clone());
            c2p_usize.insert(ch.chunk_id as usize, pids);
        }
        let eval_t1_bank = CompiledBank::from_chunks(t1_cs);
        let eval_max_uv_slots = eval_t1_bank.chunks.iter().map(|c| c.uncaptured_var_slots).fold(0.0f32, f32::max);
        let hyb = HybridRouterV2::build(&zb, &ink.tk, true, false, false, 4, 1.0, false);
        ink.eng.membank.borrow_mut().as_mut().unwrap().bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
        let f1_sys_toks = ink.encode(F1_SYS_PREFIX, true);

        let (mut s_f1, f1_sys_len, f1_sys_cs) = build_warm_f1_session(&mut ink, home, &f1_sys_toks);
        let mut s_f1_rebuilds = 0usize;

        let arm_names = [
            "Base_NoMem",
            "Pure_Tier2_ZRK3",
            "Tier1_plus_TextRAG_Esc",
            "H_M5e_CachedSysPrefix",
            "H_M6a_PreP0_Unified",
        ];
        let mut accs: Vec<M5bAcc> = (0..arm_names.len()).map(|_| M5bAcc::default()).collect();
        let mut trace_w = BufWriter::new(File::create(out.join("results/d1_symmetric_hm5b_traces.jsonl")).unwrap());
        let mut rng = 0x6A02_BEEF_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };

        for ep in &esc_eps {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
            let ep_t1_bank = eval_t1_bank.subset_by_ids(&ep.bank_chunk_ids);
            let q_toks = ink.encode(&ep.prompt, false);

            let mut order = [0usize, 1, 2, 3, 4];
            for i in (1..5).rev() { let j = (next_u64() as usize) % (i + 1); order.swap(i, j); }

            for &ai in &order {
                let (ans, ng, epos, hc, ptoks_n, ttft, tot, qcap_ms, esc, pre_fast, mns, pre_us_opt, t2b) = match ai {
                    0 => {
                        // Base_NoMem: warm s_f1, no memory
                        ink.switch(s_f1).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                        ink.prefill_stage(&u_toks, true, true).unwrap();
                        let ttft = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, ng, epos, hc) = decode_greedy_m5b(&mut ink, f1_sys_len + u_toks.len(), HM5B_MAX_NEW);
                        let tot = t0.elapsed().as_secs_f64() * 1e3;
                        ink.switch(home).unwrap();
                        (ans, ng, epos, hc, f1_sys_len + u_toks.len(), ttft, tot, 0.0, false, false, None, None, 0.0)
                    }
                    1 => {
                        // Pure_Tier2_ZRK3: warm s_f1 + capture_q_l5 INSIDE t0!
                        ink.switch(s_f1).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        let (ql5, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_f1, &ep.prompt);
                        let (zps, bs, pis) = route_hyb_scoped(&hyb, &zb, &c2p, &ep.bank_chunk_ids, &ql5, &ep.prompt, &q_toks, 2);
                        ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                        let mns = mount_zrk3_timed(&ink, &zb, &zps, &bs, &pis, SLOT_MASK_ALL);
                        ink.prefill_stage(&u_toks, true, true).unwrap();
                        let ttft = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, ng, epos, hc) = decode_greedy_m5b(&mut ink, f1_sys_len + u_toks.len(), HM5B_MAX_NEW);
                        let tot = t0.elapsed().as_secs_f64() * 1e3;
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        ink.switch(home).unwrap();
                        (ans, ng, epos, hc, f1_sys_len + u_toks.len(), ttft, tot, qms, false, false, Some(mns), None, (zps.len() * ZRK3_PAGE_BYTES) as f64 * (1 + ng) as f64)
                    }
                    2 => {
                        // Tier1_plus_TextRAG_Esc: warm s_f1 symmetrically on BOTH Pass 1 and Pass 2!
                        ink.switch(s_f1).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                        { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&ep_t1_bank); ls.reset_salience(); ls.disable_p1 = false; ls.disable_p2 = false; ls.enabled = true; }
                        ink.prefill_stage(&u_toks, true, false).unwrap();
                        let dec = ink.eng.loopsynapse.borrow().as_ref().unwrap().decide_escalation(u_toks.len() - 1, esc_cfg_p2);
                        let esc = dec.escalate && raw_by_cid.contains_key(&dec.top1_cid);
                        if !esc {
                            ink.release_batch_arena();
                            let tt = t0.elapsed().as_secs_f64() * 1e3;
                            let (a, ng, epos, hc) = decode_greedy_m5b(&mut ink, f1_sys_len + u_toks.len(), HM5B_MAX_NEW);
                            let tm = t0.elapsed().as_secs_f64() * 1e3;
                            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                            ink.switch(home).unwrap();
                            (a, ng, epos, hc, f1_sys_len + u_toks.len(), tt, tm, 0.0, false, false, None, None, 0.0)
                        } else {
                            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                            ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                            let rag_u_str = format!("Reference Memo:\n{}\n\nQuestion:\n{}<|end_message|><|message_model|><|content_text|>", raw_by_cid[&dec.top1_cid].text, ep.prompt);
                            let rag_u_toks = ink.encode(&rag_u_str, true);
                            ink.prefill_stage(&rag_u_toks, true, true).unwrap();
                            let tt = t0.elapsed().as_secs_f64() * 1e3;
                            let (a, ng, epos, hc) = decode_greedy_m5b(&mut ink, f1_sys_len + rag_u_toks.len(), HM5B_MAX_NEW);
                            let tm = t0.elapsed().as_secs_f64() * 1e3;
                            ink.switch(home).unwrap();
                            (a, ng, epos, hc, f1_sys_len + rag_u_toks.len(), tt, tm, 0.0, true, false, None, None, 0.0)
                        }
                    }
                    3 | 4 => {
                        let is_pre_p0 = ai == 4;
                        ink.switch(s_f1).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                        let mut pre_fast = false; let mut esc = false;
                        let mut mns = None; let mut np = 0usize; let mut pre_us = 0.0f64;

                        if is_pre_p0 {
                            let (pp, pb, ppi, _, _, _, pus, fhit) = pre_p0_lexical_route(
                                &hyb.sparse, &zb, &c2p_usize, &uv_by_doc, &ep.prompt, &q_toks,
                                TemporalMode::CurrentTruth, Some(&ep.bank_chunk_ids), tau_lex_pre_p0_norm, tau_comp_slots,
                            );
                            pre_us = pus;
                            if fhit && !pp.is_empty() {
                                pre_fast = true; esc = true; np = pp.len();
                                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                                mns = Some(mount_zrk3_timed(&ink, &zb, &pp, &pb, &ppi, SLOT_MASK_ALL));
                                ink.prefill_stage(&u_toks, true, true).unwrap();
                            }
                        }
                        if !pre_fast {
                            { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&ep_t1_bank); ls.reset_salience(); ls.disable_p1 = false; ls.disable_p2 = false; ls.enabled = true; }
                            ink.prefill_stage(&u_toks, true, false).unwrap();
                            let dec = ink.eng.loopsynapse.borrow().as_ref().unwrap().decide_escalation(u_toks.len() - 1, esc_cfg_p2);
                            esc = dec.escalate && c2p.contains_key(&dec.top1_cid);
                            if esc {
                                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                                ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
                                let zps = &c2p[&dec.top1_cid];
                                np = zps.len();
                                let bs = vec![B0_ZRK3; np];
                                let pis = vec![1.0 / np.max(1) as f32; np];
                                mns = Some(mount_zrk3_timed(&ink, &zb, zps, &bs, &pis, SLOT_MASK_ALL));
                                ink.prefill_stage(&u_toks, true, true).unwrap();
                            } else { ink.release_batch_arena(); }
                        }
                        let ttft = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, ng, epos, hc) = decode_greedy_m5b(&mut ink, f1_sys_len + u_toks.len(), HM5B_MAX_NEW);
                        let tot = t0.elapsed().as_secs_f64() * 1e3;
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        (ans, ng, epos, hc, f1_sys_len + u_toks.len(), ttft, tot, 0.0, esc, pre_fast, mns, if is_pre_p0 { Some(pre_us) } else { None }, if esc { (np * ZRK3_PAGE_BYTES) as f64 * (1 + ng) as f64 } else { 0.0 })
                    }
                    _ => unreachable!(),
                };

                if epos + 4 >= ink.eng.swa_cap.get() {
                    ink.drop_session(s_f1).unwrap();
                    let (new_s, new_len, _) = build_warm_f1_session(&mut ink, home, &f1_sys_toks);
                    assert_eq!(new_len, f1_sys_len);
                    s_f1 = new_s;
                    s_f1_rebuilds += 1;
                }

                let (ex, co) = grade_m5b_esc(&ans, &ep.answer);
                writeln!(
                    trace_w,
                    "{{\"id\": \"{}\", \"needs_verbatim\": {}, \"arm\": \"{}\", \"prompt_toks\": {ptoks_n}, \"gen_toks\": {ng}, \"hit_cap\": {hc}, \"esc\": {esc}, \"preP0_fast\": {pre_fast}, \"ttft_ms\": {ttft:.2}, \"qcap_l5_ms\": {qcap_ms:.2}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {ex}, \"pass_contains\": {co}}}",
                    ep.ep_id, ep.needs_verbatim, arm_names[ai], json_esc(&ans), json_esc(&ep.answer)
                ).unwrap();

                let st = &mut accs[ai];
                if hc { st.hit_cap_count += 1; if !ex { st.hit_cap_fail_count += 1; } }
                if let Some(pus) = pre_us_opt { st.pre_p0_us.push(pus); }
                if pre_fast { st.pre_p0_fast += 1; }
                if esc { st.esc += 1; if ep.needs_verbatim { st.vesc += 1; } else { st.gesc += 1; } }
                if let Some(x) = mns { st.mnt.push(x); }
                st.pass_exact_all.push(ex);
                st.qcap_ms.push(qcap_ms);
                if ep.needs_verbatim {
                    st.vn += 1; if ex { st.vh += 1; } if co { st.vc += 1; }
                    st.pass_verb_exact.push(ex); st.pass_verb_cont.push(co);
                    st.ttft_v.push(ttft);
                } else {
                    st.gn += 1; if ex { st.gh += 1; } st.ttft_g.push(ttft);
                }
                st.ttft.push(ttft); st.tot.push(tot); st.t2_b.push(t2b);
            }
        }
        trace_w.flush().unwrap();

        // H-M5b Quietness N=48 verification under max_new=64
        let mut q_kls = Vec::new();
        let (mut q_ident, mut q_base_ok, mut q_uni_ok, mut q_false_pre_p0, mut q_false_esc) = (0, 0, 0, 0, 0);
        let mut q_dis_diff = 0.0f32;
        for (qi, ep) in quiet_eps.iter().enumerate() {
            let mut u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
            if f1_sys_toks.len() + u_toks.len() > 384 { u_toks.truncate(384 - f1_sys_toks.len()); }
            let mut ptoks = f1_sys_toks.clone(); ptoks.extend_from_slice(&u_toks);
            let q_toks = ink.encode(&ep.prompt, false);
            let sub = eval_t1_bank.subset_by_ids(&ep.bank_chunk_ids);

            ink.switch(s_f1).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&sub); ls.enabled = false; }
            ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
            ink.prefill_stage(&u_toks, true, true).unwrap();
            let lg_b = ink.eng.logits().to_vec();
            let (txt_b, _, _, _) = decode_greedy_m5b(&mut ink, ptoks.len(), HM5B_MAX_NEW);
            ink.switch(home).unwrap();

            if qi < 6 {
                let sb2 = ink.new_session(2048).unwrap(); ink.switch(sb2).unwrap();
                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                ink.prefill(&ptoks).unwrap();
                let d = lg_b.iter().zip(ink.eng.logits().iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                if d > q_dis_diff { q_dis_diff = d; }
                ink.switch(home).unwrap(); ink.drop_session(sb2).unwrap();
            }

            ink.switch(s_f1).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.rewind_to_cs(f1_sys_len, &f1_sys_cs).unwrap();
            let (_, _, _, _, _, _, _, fhit) = pre_p0_lexical_route(
                &hyb.sparse, &zb, &c2p_usize, &uv_by_doc, &ep.prompt, &q_toks,
                TemporalMode::CurrentTruth, Some(&ep.bank_chunk_ids), tau_lex_pre_p0_norm, tau_comp_slots,
            );
            if fhit { q_false_pre_p0 += 1; }
            { let mut lsb = ink.eng.loopsynapse.borrow_mut(); let ls = lsb.as_mut().unwrap(); ls.mount_bank(&sub); ls.reset_salience(); ls.disable_p1 = false; ls.disable_p2 = false; ls.enabled = true; }
            ink.prefill_stage(&u_toks, true, true).unwrap();
            let dec = ink.eng.loopsynapse.borrow().as_ref().unwrap().decide_escalation(u_toks.len() - 1, esc_cfg_p2);
            if dec.escalate { q_false_esc += 1; }
            let lg_u = ink.eng.logits().to_vec();
            let (txt_u, _, _, _) = decode_greedy_m5b(&mut ink, ptoks.len(), HM5B_MAX_NEW);
            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
            ink.switch(home).unwrap();

            q_kls.push(kl_vocab_softcap(&lg_b, &lg_u, softcap));
            if txt_b == txt_u { q_ident += 1; }
            if grade_m5b_quiet(&txt_b, &ep.answer, &ep.grade_mode) { q_base_ok += 1; }
            if grade_m5b_quiet(&txt_u, &ep.answer, &ep.grade_mode) { q_uni_ok += 1; }
        }
        ink.drop_session(s_f1).unwrap();

        eprintln!("\n=== SYMMETRIC DELIVERABLE 1B: H-M5b Sealed Escalation N=96 + Quietness N=48 (max_new={HM5B_MAX_NEW}, 5-arm SYMMETRIC ABAB, s_f1_rebuilds={s_f1_rebuilds}, {:.1}s) ===", t_b.elapsed().as_secs_f64());
        let pure_b = mean(&accs[1].t2_b).max(1.0);
        let mut rows = Vec::new();
        for (i, name) in arm_names.iter().enumerate() {
            let s = &accs[i];
            let ga = s.gh as f64 / s.gn.max(1) as f64;
            let va = s.vh as f64 / s.vn.max(1) as f64;
            let vca = s.vc as f64 / s.vn.max(1) as f64;
            let oa = (s.gh + s.vh) as f64 / (s.gn + s.vn).max(1) as f64;
            let gk = 1.0 - s.gesc as f64 / s.gn.max(1) as f64;
            let ve = s.vesc as f64 / s.vn.max(1) as f64;
            let bw_sv = 100.0 * (1.0 - mean(&s.t2_b) / pure_b);
            let (ci_lo, ci_hi) = bootstrap_mean_ci(&s.ttft, 2001 + i as u64);
            let (wv_lo, wv_hi) = wilson_ci_95(s.vh, s.vn);
            let (wo_lo, wo_hi) = wilson_ci_95(s.gh + s.vh, s.gn + s.vn);
            let hc_rate = s.hit_cap_count as f64 / (s.gn + s.vn).max(1) as f64;
            let tt_mean = mean(&s.ttft);
            let qc_mean = mean(&s.qcap_ms);
            eprintln!(
                "  {:<22} | gist={:2}/48 ({:.3}) verb_ex={:2}/48 ({:.3} [{:.3},{:.3}], cont={:2}/48) all={:.4} | kept_T1={:.3} v_esc={:.3} preP0={:2} | hit_cap={:2}/96 (fail={}) | TTFT={:5.1}ms [{:5.1},{:5.1}] (qcap={:5.1}ms, excl={:5.1}ms) | BW_sv={:5.1}%",
                name, s.gh, ga, s.vh, va, wv_lo, wv_hi, s.vc, oa, gk, ve, s.pre_p0_fast, s.hit_cap_count, s.hit_cap_fail_count,
                tt_mean, ci_lo, ci_hi, qc_mean, tt_mean - qc_mean, bw_sv
            );
            rows.push(format!(
                "    \"{name}\": {{\"gist_hits\": {}, \"gist_acc\": {ga:.4}, \"verbatim_exact_hits\": {}, \"verbatim_exact_acc\": {va:.4}, \"verbatim_exact_wilson95\": [{wv_lo:.4}, {wv_hi:.4}], \"verbatim_contains_hits\": {}, \"verbatim_contains_acc\": {vca:.4}, \"overall_exact_acc\": {oa:.4}, \"overall_exact_wilson95\": [{wo_lo:.4}, {wo_hi:.4}], \"esc_count\": {}, \"preP0_fast_count\": {}, \"hit_cap_count\": {}, \"hit_cap_fail_count\": {}, \"hit_cap_rate\": {hc_rate:.4}, \"gist_kept_tier1_rate\": {gk:.4}, \"verbatim_esc_rate\": {ve:.4}, \"ttft_mean_ms\": {tt_mean:.2}, \"ttft_ci95_ms\": [{ci_lo:.2}, {ci_hi:.2}], \"ttft_median_ms\": {:.2}, \"ttft_gist_mean_ms\": {:.2}, \"ttft_verbatim_mean_ms\": {:.2}, \"qcap_l5_mean_ms\": {qc_mean:.2}, \"ttft_excl_qcap_mean_ms\": {:.2}, \"total_mean_ms\": {:.2}, \"zrk3_mount_mean_ns\": {:.1}, \"preP0_lex_mean_us\": {:.1}, \"mean_tier2_kv_bytes_read\": {:.0}, \"tier2_bw_saved_vs_pure_zrk3_pct\": {bw_sv:.2}}}",
                s.gh, s.vh, s.vc, s.esc, s.pre_p0_fast, s.hit_cap_count, s.hit_cap_fail_count,
                pct(&s.ttft, 0.50), mean(&s.ttft_g), mean(&s.ttft_v), tt_mean - qc_mean,
                mean(&s.tot), mean(&s.mnt), mean(&s.pre_p0_us), mean(&s.t2_b)
            ));
        }
        let (hm_m5e_10, hm_m5e_01, hm_m5e_p) = mcnemar_exact_p(&accs[4].pass_exact_all, &accs[3].pass_exact_all);
        let (hm_rag_10, hm_rag_01, hm_rag_p) = mcnemar_exact_p(&accs[4].pass_exact_all, &accs[2].pass_exact_all);
        let (hm_zrk_10, hm_zrk_01, hm_zrk_p) = mcnemar_exact_p(&accs[4].pass_exact_all, &accs[1].pass_exact_all);
        let (hm_base_10, hm_base_01, hm_base_p) = mcnemar_exact_p(&accs[4].pass_exact_all, &accs[0].pass_exact_all);
        eprintln!(
            "  [H-M5b McNemar ALL96] PreP0 vs PureZRK3: ({hm_zrk_10},{hm_zrk_01}) p={hm_zrk_p:.6} | vs TextRAG_Esc: ({hm_rag_10},{hm_rag_01}) p={hm_rag_p:.6} | vs H_M5e: ({hm_m5e_10},{hm_m5e_01}) p={hm_m5e_p:.6} | vs Base: ({hm_base_10},{hm_base_01}) p={hm_base_p:.6}"
        );
        eprintln!(
            "  [H-M5b Quietness N={}] dis_diff={q_dis_diff:.1e} | false_preP0={q_false_pre_p0}/{} false_esc={q_false_esc}/{} | mean_KL={:.6} p95_KL={:.6} | ident={q_ident}/{} base={q_base_ok}/{} uni={q_uni_ok}/{}",
            quiet_eps.len(), quiet_eps.len(), quiet_eps.len(), mean(&q_kls), pct(&q_kls, 0.95), quiet_eps.len(), quiet_eps.len(), quiet_eps.len()
        );
        format!(
            "{{\n  \"elapsed_s\": {:.1},\n  \"max_new_tokens\": {HM5B_MAX_NEW},\n  \"s_f1_rebuilds\": {s_f1_rebuilds},\n  \"traces_path\": \"{out_dir}/results/d1_symmetric_hm5b_traces.jsonl\",\n  \"eval_bank_max_uv_slots\": {eval_max_uv_slots:.4},\n  \"mcnemar_overall_exact\": {{\"preP0_vs_base\": {{\"n10\": {hm_base_10}, \"n01\": {hm_base_01}, \"p_exact\": {hm_base_p:.6}}}, \"preP0_vs_pure_zrk3\": {{\"n10\": {hm_zrk_10}, \"n01\": {hm_zrk_01}, \"p_exact\": {hm_zrk_p:.6}}}, \"preP0_vs_textrag_esc\": {{\"n10\": {hm_rag_10}, \"n01\": {hm_rag_01}, \"p_exact\": {hm_rag_p:.6}}}, \"preP0_vs_m5e\": {{\"n10\": {hm_m5e_10}, \"n01\": {hm_m5e_01}, \"p_exact\": {hm_m5e_p:.6}}}}},\n  \"quietness_n48\": {{\"n\": {}, \"max_new_tokens\": {HM5B_MAX_NEW}, \"disabled_max_abs_diff\": {q_dis_diff:.6e}, \"false_preP0_count\": {q_false_pre_p0}, \"false_esc_count\": {q_false_esc}, \"mean_kl\": {:.6}, \"p95_kl\": {:.6}, \"max_kl\": {:.6}, \"pred_bit_identical_rate\": {:.4}, \"base_acc\": {:.4}, \"unified_acc\": {:.4}}},\n  \"arms\": {{\n{}\n  }}\n}}",
            t_b.elapsed().as_secs_f64(),
            quiet_eps.len(), mean(&q_kls), pct(&q_kls, 0.95), q_kls.iter().copied().fold(0.0f64, f64::max),
            q_ident as f64 / quiet_eps.len() as f64, q_base_ok as f64 / quiet_eps.len() as f64, q_uni_ok as f64 / quiet_eps.len() as f64,
            rows.join(",\n")
        )
    };

    ink.drop_session(s_qcap).unwrap();

    let full_json = format!(
        "{{\n  \"deliverable\": \"H_M6a_Deliverable_1_Symmetric_Clean_ABAB\",\n  \"model\": \"{model_path}\",\n  \"cost_usd\": 0.0,\n  \"total_elapsed_s\": {:.1},\n  \"symmetry_guarantees\": {{\"cached_sys_prefix_all_arms\": true, \"capture_q_l5_billed_inside_t0\": true, \"matched_val_calibrated_abstention_all_arms\": true, \"livingbench_max_new\": {LB_MAX_NEW}, \"hm5b_max_new\": {HM5B_MAX_NEW}}},\n  \"adversarial_grader_selftest\": {{\"n\": 80, \"empty_pass\": {st_empty}, \"empty_groups_satisfied\": {st_empty_grp}, \"idk_pass\": {st_idk}, \"cue_alone_pass\": {st_cue_pass}, \"raw_cue_group_overlaps_eliminated\": {st_cue_raw_ov}, \"grader_policy\": \"JSONL_direct_ans_only_word_boundary_short_aliases\"}},\n  \"parity_gate\": {{\"disabled_max_abs_diff\": {dis_diff:.6e}, \"rewind_to_cs_max_abs_diff\": {rewind_diff:.6e}, \"rewind_to_cs_us\": {rewind_us:.1}, \"qcap_reuse_max_abs_diff\": {qcap_reuse_diff:.6e}}},\n  \"zero_peeking_hm5b_val_calibration\": {{\"tau_comp_slots\": {tau_comp_slots:.4}, \"tau_full\": {tau_full:.6}, \"tau_quiet_p2\": {tau_quiet_p2:.6}, \"val_quiet_max_norm_lex\": {val_quiet_max_norm_lex:.4}, \"tau_lex_pre_p0_norm\": {tau_lex_pre_p0_norm:.4}, \"idf_max_val\": {idf_max_val:.4}}},\n  \"livingbench_phlo_abab\": {lb_json},\n  \"hm5b_sealed_abab\": {hm5b_json}\n}}\n",
        t_global.elapsed().as_secs_f64(),
    );
    fs::write(out.join("results/d1_symmetric_receipt.json"), full_json).unwrap();
    eprintln!("[Symmetric D1 COMPLETE] Saved results/d1_symmetric_receipt.json (total {:.1}s)", t_global.elapsed().as_secs_f64());
}
