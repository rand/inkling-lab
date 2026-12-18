//! H-M6f 100% Symmetric 8-Arm M5 Max Metal 4 (`Inkling-2-Mini-Q4_K_M`, `$0` local) Unified Benchmark Suite
//! for `LoopSynapse v5.2 / v5.3` (`M=12` = 2 soft gist + 10 sharp carved slots) + `ZRK3` Tier-2.
//!
//! Parameterized CLI:
//!   m6f_unified_8arm_bench --ckpt <safetensors_or_dir> --tag <v53_8arm> --out-dir <dir> [--suite all|hm5b|livingbench]
//!   Env overrides: `PHLO_MODEL_PATH` (default `./models/Inkling-2-Mini-Q4_K_M.gguf`), `PHLO_SCRATCH_DIR` (default `.`).
//!
//! Closes EVERY Rust/Metal 4 harness & parity blocker from `loopsynapse-two-tier-memory.review_gate.json`:
//!   1. Stage 0+1: Fail-closed 0/80 adversarial grader self-test + 0.0e0 parity assertions (disabled drift,
//!      `rewind_to_cs`, reusable `s_qcap`, warm `s_cached` start+end) + STRICT zero-peeking calibration on
//!      `H-M5b val` ONLY (`tau_comp_slots`, `tau_uv`, `tau_r`, raw unsaturated `tau_full_logit`, `tau_quiet`,
//!      and `eff_lex_thr_lb`) — ZERO hardcoded thresholds!
//!   2. Suite A (`H-M5b` Sealed Q4_K_M):
//!      - Core N=144 (`Base_NoMem`, `k=2`, `k=1`, `ShuffledValues`, per-family breakdown + McNemar)
//!      - Counterfactual Rewrite N=108 (BOTH `k=2` AND `k=1`, 0 SGD, `stale=0`, per-family + McNemar)
//!      - Bitemporal Live N=18 (`pre_v1 -> post_cur_v2 / prior_v1`, 0 SGD)
//!      - `Sigma_r` Escalation N=96 (raw unsaturated `esc_full_logit >= tau_full_logit`, BOTH all-96 AND
//!        `top1_hit`-conditioned metrics, live BOS-fixed ZRK3, AND all 3 counterfactual `Sigma_u` controls:
//!        `zero_sigma_u`, `non_crypto_swap`, `dropped_span_flip` with live GPU `r_est` assertion `< 1e-4`!)
//!      - Quietness N=48 (64 distractors): logs BOTH final-token `last_g_p1/g_p2` AND all-prompt-token
//!        `max_prompt_g_p1/g_p2`, `mean_KL`, `excl_max_KL`, `p95_KL`, `max_KL`, `pred_bit_identical_rate`,
//!        `base_acc`, `mem_acc`, AND emits ALL 48 quietness rows into `hm5b_traces_<tag>.jsonl`!
//!   3. Suite B (`LivingBench-Phlo`, N=80, `decode_256`, 100% Symmetric 8-Arm ABAB, `Sampler temp=0.6/top_k=40/top_p=0.95`):
//!      - Warm `CachedSysPrefix` on ALL 8 ARMS + SWA wraparound guard + 10q cold-vs-warm prefix subsidy ref
//!      - `capture_q_l5_fast` (`s_qcap`, `0.0e0` parity) billed STRICTLY INSIDE `t0` with separate breakdown
//!      - Identical val-calibrated abstention (`eff_lex_thr_lb`) across ALL arms
//!      - All 8 symmetric arms:
//!          0: `Base_NoMem`
//!          1: `Pure_Tier1`
//!          2: `Pure_Tier2_ZRK3_DenseL5`
//!          3: `Pure_Tier2_ZRK3_SparseLex`
//!          4: `TwoTier_NoPreP0`
//!          5: `TwoTier_PreP0_Unified`
//!          6: `TextRAG_DenseL5`
//!          7: `TextRAG_SparseLex`
//!      - All-prompt-token `max_prompt_g_p1/g_p2` on `Unrel20` + `hit_cap_count/fail/rate` + full 640-row traces!
//!
//! Hard Invariant: ZERO `temperature: 0` anywhere (H-M5b uses greedy argmax over logits; LivingBench uses
//! `Sampler::new(0.6, 40, 0.95, softcap, seed)`).

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::engine::E;
use inkling::loopsynapse::{
    dot_f32, extract_native_kv_from_engine, l2_norm_vec, matvec, mlp_delta, orthonormal_basis_svd,
    parse_json, project_out_basis, rms_norm_rows, rms_norm_vec, sigm, softmax3, softmax_inplace,
    CompiledBank, CompiledChunk, JsonVal, LoopSynapseWeights,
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
use std::path::{Path, PathBuf};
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
const HM5B_CORE_MAX_NEW: usize = 14;
const HM5B_ESC_MAX_NEW: usize = 16;

const LB_SYS_PROMPT: &str = "You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 1-3 short sentences.";
const F1_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>";

// ---------------------------------------------------------------------------
// Data Records & Parsers
// ---------------------------------------------------------------------------

struct LbChunk {
    chunk_id: usize,
    slug: String,
    version: String,
    supersedes_id: i32,
    source: String,
    situation_keys: Vec<String>,
    text: String,
}

struct LbTask {
    tid: String,
    mode: String,
    target_chunk_id: i32,
    question: String,
    cue: String,
    accept_groups: Vec<Vec<String>>,
    forbid_any: Vec<String>,
}

#[derive(Clone)]
struct M5bChunk {
    chunk_id: i64,
    t_valid: i64,
    supersedes_id: Option<i64>,
    text: String,
}

#[derive(Clone)]
struct M5bEpisode {
    ep_id: String,
    family: String,
    prompt: String,
    formatted_prompt: String,
    answer: String,
    grade_mode: String,
    gold_chunk_id: i64,
    bank_chunk_ids: Vec<i64>,
    needs_verbatim: bool,
}

#[derive(Clone)]
struct CfRec {
    episode_id: String,
    family: String,
    gold_chunk_id: i64,
    irrel_chunk_id: i64,
    cf_chunk_text: String,
    irrel_chunk_text: String,
    orig_answer: String,
    cf_answer: String,
}

#[derive(Clone)]
struct BitempLiveRec {
    entity: String,
    pre_bank_ids: Vec<i64>,
    post_bank_ids: Vec<i64>,
    q_cur_formatted: String,
    q_old_formatted: String,
    v1: String,
    v2: String,
}

fn load_weights_flex(ckpt: &Path) -> Result<LoopSynapseWeights, String> {
    if ckpt.is_file() {
        let dir = ckpt.parent().ok_or_else(|| format!("no parent dir for {}", ckpt.display()))?;
        let cfg_path = {
            let p1 = dir.join("config.json");
            let p2 = dir.join("checkpoint_config.json");
            if p1.is_file() { p1 } else if p2.is_file() { p2 } else {
                return Err(format!("neither config.json nor checkpoint_config.json found in {}", dir.display()));
            }
        };
        LoopSynapseWeights::load_files(&cfg_path, ckpt)
    } else {
        LoopSynapseWeights::load_dir(ckpt)
    }
}

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String { o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default() }
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 { o.get(k).map(|v| v.as_f64().round() as i64).unwrap_or(0) }
fn j_opt_i64(o: &HashMap<String, JsonVal>, k: &str) -> Option<i64> { match o.get(k) { Some(JsonVal::Num(x)) => Some(x.round() as i64), _ => None } }
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool {
    match o.get(k) {
        Some(JsonVal::Bool(b)) => *b,
        Some(JsonVal::Num(x)) => *x != 0.0,
        _ => false,
    }
}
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
    BufReader::new(File::open(path).unwrap()).lines().map(|x| x.unwrap()).filter(|l| !l.trim().is_empty()).map(|l| {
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
    }).collect()
}

fn load_lb_tasks_jsonl(path: &Path) -> Vec<LbTask> {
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
            target_chunk_id: j_i64(o, "target_chunk_id") as i32,
            question: j_str(o, "question"),
            cue: j_str(o, "cue"),
            accept_groups: ag,
            forbid_any: fa,
        }
    }).collect()
}

fn load_m5b_bank(p: &Path) -> Vec<M5bChunk> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap();
        let o = v.as_obj();
        M5bChunk {
            chunk_id: j_i64(o, "chunk_id"),
            t_valid: j_opt_i64(o, "t_valid").unwrap_or(10),
            supersedes_id: j_opt_i64(o, "supersedes_id"),
            text: j_str(o, "text"),
        }
    }).collect()
}

fn load_m5b_eps(p: &Path) -> Vec<M5bEpisode> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).enumerate().map(|(idx, l)| {
        let v = parse_json(l).unwrap();
        let o = v.as_obj();
        let gm = match o.get("grade_mode") { Some(JsonVal::Str(s)) => s.clone(), _ => "exact".to_string() };
        let eid = o.get("episode_id").map(|x| x.as_str().to_string()).unwrap_or_else(|| format!("ep_{idx:04}"));
        M5bEpisode {
            ep_id: eid,
            family: j_str(o, "family"),
            prompt: j_str(o, "prompt"),
            formatted_prompt: j_str(o, "formatted_prompt"),
            answer: j_str(o, "answer"),
            grade_mode: gm,
            gold_chunk_id: j_opt_i64(o, "gold_chunk_id").unwrap_or(-1),
            bank_chunk_ids: j_i64_vec(o, "bank_chunk_ids"),
            needs_verbatim: j_bool(o, "needs_verbatim"),
        }
    }).collect()
}

fn load_cf_records(p: &Path) -> Vec<CfRec> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap();
        let o = v.as_obj();
        CfRec {
            episode_id: j_str(o, "episode_id"),
            family: j_str(o, "family"),
            gold_chunk_id: j_i64(o, "gold_chunk_id"),
            irrel_chunk_id: j_i64(o, "irrel_chunk_id"),
            cf_chunk_text: j_str(o, "cf_chunk_text"),
            irrel_chunk_text: j_str(o, "irrel_chunk_text"),
            orig_answer: j_str(o, "orig_answer"),
            cf_answer: j_str(o, "cf_answer"),
        }
    }).collect()
}

fn load_bitemp_live(p: &Path) -> Vec<BitempLiveRec> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap();
        let o = v.as_obj();
        BitempLiveRec {
            entity: j_str(o, "entity"),
            pre_bank_ids: j_i64_vec(o, "pre_supersession_bank_ids"),
            post_bank_ids: j_i64_vec(o, "post_supersession_bank_ids"),
            q_cur_formatted: j_str(o, "q_cur_formatted"),
            q_old_formatted: j_str(o, "q_old_formatted"),
            v1: j_str(o, "v1"),
            v2: j_str(o, "v2"),
        }
    }).collect()
}

// ---------------------------------------------------------------------------
// Clean Hamel-Audited Graders & Statistical Helpers
// ---------------------------------------------------------------------------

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
    assert_eq!(empty_pass, 0, "Adversarial self-test FAILED: empty string passed!");
    assert_eq!(empty_groups, 0, "Adversarial self-test FAILED: empty string satisfied accept groups!");
    assert_eq!(idk_pass, 0, "Adversarial self-test FAILED: 'I do not know.' passed!");
    assert_eq!(cue_only_pass, 0, "Adversarial self-test FAILED: cue alone passed!");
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
        } else {
            np.clone()
        };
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
                let st = i;
                i += 1;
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

fn compute_auroc(labels: &[bool], scores: &[f32]) -> f64 {
    let mut pairs: Vec<(f32, bool)> = scores.iter().copied().zip(labels.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let n_pos = pairs.iter().filter(|x| x.1).count();
    let n_neg = pairs.len() - n_pos;
    if n_pos == 0 || n_neg == 0 { return 0.5; }
    let mut rank_sum_pos = 0.0f64;
    let mut i = 0;
    while i < pairs.len() {
        let mut j = i;
        while j < pairs.len() && pairs[j].0 == pairs[i].0 { j += 1; }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j { if pairs[k].1 { rank_sum_pos += avg_rank; } }
        i = j;
    }
    (rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0) / ((n_pos * n_neg) as f64)
}

fn calibrate_threshold_for_recall(labels: &[bool], scores: &[f32], target_recall: f64) -> f32 {
    let n_pos = labels.iter().filter(|&&y| y).count();
    let mut uniq = scores.to_vec();
    uniq.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    uniq.dedup();
    let mut best_thr = *uniq.last().unwrap_or(&0.0);
    let mut best_prec = (n_pos as f64) / (labels.len().max(1) as f64);
    for thr in uniq {
        let (mut tp, mut fp) = (0usize, 0usize);
        for (&s, &y) in scores.iter().zip(labels.iter()) {
            if s >= thr { if y { tp += 1; } else { fp += 1; } }
        }
        let rec = tp as f64 / n_pos.max(1) as f64;
        let prec = tp as f64 / (tp + fp).max(1) as f64;
        if rec >= target_recall && prec >= best_prec {
            best_thr = thr;
            best_prec = prec;
        }
    }
    best_thr
}

fn kl_vocab_softcap(p_logits: &[f32], q_logits: &[f32], softcap: f32) -> f64 {
    let cap = |x: f32| -> f64 {
        let xf = x as f64;
        if softcap > 0.0 { let sc = softcap as f64; sc * (xf / sc).tanh() } else { xf }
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

fn argmax_f32(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0 as u32
}
fn mean(v: &[f64]) -> f64 { if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }
fn mean_excl_max(v: &[f64]) -> f64 {
    if v.len() <= 1 { return 0.0; }
    let mx = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (v.iter().sum::<f64>() - mx) / ((v.len() - 1) as f64)
}
fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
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

// ---------------------------------------------------------------------------
// Exact Local SVD + Counterfactual Sigma_u Helper (for dropped_span_flip!)
// ---------------------------------------------------------------------------

fn symmetric_jacobi_eigen_local(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n { v[i * n + i] = 1.0; }
    for _ in 0..60 {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off { max_off = abs_apq; }
                if abs_apq < 1e-13 { continue; }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 { 1.0 / (tau + (1.0 + tau * tau).sqrt()) } else { -1.0 / (-tau + (1.0 + tau * tau).sqrt()) };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = s / (1.0 + c);
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r == p || r == q { continue; }
                    let arp = a[r * n + p];
                    let arq = a[r * n + q];
                    let nrp = arp - s * (arq + h * arp);
                    let nrq = arq + s * (arp - h * arq);
                    a[r * n + p] = nrp; a[p * n + r] = nrp;
                    a[r * n + q] = nrq; a[q * n + r] = nrq;
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = vrp - s * (vrq + h * vrp);
                    v[r * n + q] = vrq + s * (vrp - h * vrq);
                }
            }
        }
        if max_off < 1e-12 { break; }
    }
    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut vals = Vec::with_capacity(n);
    let mut vecs = Vec::with_capacity(n);
    for (lam, col) in pairs {
        vals.push(lam.max(0.0));
        let mut vec = Vec::with_capacity(n);
        for r in 0..n { vec.push(v[r * n + col]); }
        vecs.push(vec);
    }
    (vals, vecs)
}

fn top_svd_right_local(ei: &[f32], vl: usize, d_k: usize, rank: usize) -> (Vec<f32>, Vec<Vec<f32>>) {
    let k_use = rank.min(vl).min(d_k);
    if vl <= d_k {
        let mut g = vec![0.0f64; vl * vl];
        for i in 0..vl {
            let ri = &ei[i * d_k..(i + 1) * d_k];
            for j in i..vl {
                let rj = &ei[j * d_k..(j + 1) * d_k];
                let mut s = 0.0f64;
                for c in 0..d_k { s += (ri[c] as f64) * (rj[c] as f64); }
                g[i * vl + j] = s;
                g[j * vl + i] = s;
            }
        }
        let (lams, u_vecs) = symmetric_jacobi_eigen_local(g, vl);
        let mut s_vals = Vec::with_capacity(k_use);
        let mut vh_rows = Vec::with_capacity(k_use);
        for k in 0..k_use {
            let sv = lams[k].sqrt();
            s_vals.push(sv as f32);
            let mut v_row = vec![0.0f32; d_k];
            if sv > 1e-12 {
                let inv_s = 1.0 / sv;
                for c in 0..d_k {
                    let mut acc = 0.0f64;
                    for i in 0..vl { acc += (ei[i * d_k + c] as f64) * u_vecs[k][i]; }
                    v_row[c] = (acc * inv_s) as f32;
                }
            }
            vh_rows.push(v_row);
        }
        (s_vals, vh_rows)
    } else {
        let mut h = vec![0.0f64; d_k * d_k];
        for r in 0..vl {
            let row = &ei[r * d_k..(r + 1) * d_k];
            for i in 0..d_k {
                let ri = row[i] as f64;
                for j in i..d_k { h[i * d_k + j] += ri * (row[j] as f64); }
            }
        }
        for i in 0..d_k { for j in 0..i { h[i * d_k + j] = h[j * d_k + i]; } }
        let (lams, v_vecs) = symmetric_jacobi_eigen_local(h, d_k);
        let mut s_vals = Vec::with_capacity(k_use);
        let mut vh_rows = Vec::with_capacity(k_use);
        for k in 0..k_use {
            s_vals.push(lams[k].sqrt() as f32);
            vh_rows.push(v_vecs[k].iter().map(|&x| x as f32).collect());
        }
        (s_vals, vh_rows)
    }
}

/// Exact replica of `Phi_enc` v5.1/v5.2 `Sigma_u` + `sigma_iso` with custom `c_sharp_override` (len = `seq_len`).
fn compile_sigma_u_with_c_sharp_override(
    w: &LoopSynapseWeights,
    h_embed: &[f32],
    h_l11_p2: &[f32],
    h_l17_p2: &[f32],
    seq_len: usize,
    c_sharp: &[f32],
) -> (Vec<f32>, f32) {
    let d = w.cfg.hidden_size;
    let g = w.cfg.num_kv_heads;
    let m_gist = w.cfg.num_gist_slots;
    let dk = w.cfg.d_k;
    let dkh = w.cfg.d_k_head();
    let r_sk = w.cfg.rank_sketch;
    let w_esc = w.shared_esc_w.as_ref().expect("v5.1/v5.2 shared_esc_w required");
    let pw = w.enc_p2.as_ref().or(w.enc_p1.as_ref()).unwrap();

    let e_n = rms_norm_rows(h_embed, seq_len, d, 1e-6);
    let l11_n = rms_norm_rows(h_l11_p2, seq_len, d, 1e-6);
    let l17_n = rms_norm_rows(h_l17_p2, seq_len, d, 1e-6);
    let wm = softmax3(pw.layer_mix);
    let mut h_sk = vec![0.0f32; seq_len * d];
    for i in 0..seq_len * d {
        h_sk[i] = wm[0] * e_n[i] + wm[1] * l11_n[i] + wm[2] * l17_n[i];
    }

    // Gist attention mean (identical to compile_chunk_cpu)
    let inv_sqrt_dkh = 1.0f32 / (dkh as f32).sqrt();
    let mut k_tok = vec![0.0f32; seq_len * dk];
    for l in 0..seq_len {
        let h = &h_sk[l * d..(l + 1) * d];
        let kt = &mut k_tok[l * dk..(l + 1) * dk];
        for r in 0..dk { kt[r] = dot_f32(&pw.w_enc_k[r * d..(r + 1) * d], h); }
    }
    let mut attn_mean = vec![0.0f32; m_gist * seq_len];
    if m_gist > 0 {
        for gi in 0..g {
            let tau = pw.log_tau_enc[gi].exp().clamp(1.0, 16.0);
            let scale = tau * inv_sqrt_dkh;
            for mi in 0..m_gist {
                let q = &pw.slot_queries[(gi * m_gist + mi) * dkh..(gi * m_gist + mi + 1) * dkh];
                let mut row = vec![0.0f32; seq_len];
                for l in 0..seq_len {
                    let kt = &k_tok[l * dk + gi * dkh..l * dk + (gi + 1) * dkh];
                    row[l] = dot_f32(q, kt) * scale;
                }
                softmax_inplace(&mut row);
                for l in 0..seq_len { attn_mean[mi * seq_len + l] += row[l] / (g as f32); }
            }
        }
    }

    let mut kt_raw = vec![0.0f32; seq_len * dk];
    for l in 0..seq_len {
        let h = &h_sk[l * d..(l + 1) * d];
        let dst = &mut kt_raw[l * dk..(l + 1) * dk];
        for r in 0..dk { dst[r] = dot_f32(&w_esc[r * d..(r + 1) * d], h); }
    }
    let kt_n = rms_norm_rows(&kt_raw, seq_len, dk, 1e-6);

    let q_gist = if m_gist > 0 {
        let mut ks_gist = vec![0.0f32; m_gist * dk];
        for mi in 0..m_gist {
            for l in 0..seq_len {
                let wt = attn_mean[mi * seq_len + l];
                for c in 0..dk { ks_gist[mi * dk + c] += wt * kt_n[l * dk + c]; }
            }
        }
        orthonormal_basis_svd(&ks_gist, m_gist, dk, 1e-5)
    } else {
        Vec::new()
    };

    let mut e_k = vec![0.0f32; seq_len * dk];
    let mut total_ek_sq = 0.0f64;
    for l in 0..seq_len {
        let uncarved = 1.0 - c_sharp[l];
        if uncarved <= 0.0 { continue; }
        let res = project_out_basis(&kt_n[l * dk..(l + 1) * dk], &q_gist);
        for c in 0..dk {
            let v = uncarved * res[c];
            e_k[l * dk + c] = v;
            total_ek_sq += (v as f64) * (v as f64);
        }
    }

    let denom = seq_len.max(1) as f64;
    let total_e = (total_ek_sq / denom) as f32;
    let mut sigma_u = vec![0.0f32; dk * r_sk];
    let sigma_iso = if seq_len >= 2 && total_e > 1e-9 {
        let (s_vals, vh_rows) = top_svd_right_local(&e_k, seq_len, dk, r_sk);
        let k_use = s_vals.len().min(r_sk);
        let inv_sqrt_denom = 1.0f32 / (denom.sqrt() as f32);
        let mut captured = 0.0f64;
        for k in 0..k_use {
            let sv = s_vals[k];
            captured += (sv as f64) * (sv as f64);
            let sc = sv * inv_sqrt_denom;
            for c in 0..dk { sigma_u[c * r_sk + k] = vh_rows[k][c] * sc; }
        }
        captured /= denom;
        (((total_e as f64) - captured) / (dk as f64)).max(0.0) as f32
    } else {
        total_e / (dk as f32)
    };
    (sigma_u, sigma_iso)
}

fn eval_r_est_from_q_esc(q_esc: &[f32], sigma_u: &[f32], sigma_iso: f32, dk: usize, r_sk: usize) -> f32 {
    let mut proj_sq = 0.0f32;
    for ri in 0..r_sk {
        let mut p = 0.0f32;
        for c in 0..dk { p += q_esc[c] * sigma_u[c * r_sk + ri]; }
        proj_sq += p * p;
    }
    sigma_iso + proj_sq
}

// ---------------------------------------------------------------------------
// Live Compilation, Routing, Escalation & Generation Primitives
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct EscCfgV52 {
    tau_quiet: f32,
    tau_full_logit: f32,
    tau_uv: f32,
    tau_comp_slots: f32,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
struct EscDecV52 {
    top1_cid: i64,
    g_p1: f32,
    g_p2: f32,
    r_est: f32,
    uv_top1: f32,
    esc_full_logit: f32,
    is_quiet_abstain: bool,
    trig_logit: bool,
    trig_uv: bool,
    trig_comp_slots: bool,
    escalate: bool,
}

fn decide_escalation_v52(ink: &Inkling, tok_idx: usize, cfg: EscCfgV52) -> EscDecV52 {
    let lsb = ink.eng.loopsynapse.borrow();
    let ls = lsb.as_ref().unwrap();
    let ro = ls.read_route_out(tok_idx);
    let (g_p1, g_p2) = ls.read_gates(tok_idx);
    let idx = ro.topk_idx[0];
    let (top1_cid, comp_slots) = if idx >= 0 && (idx as usize) < ls.bank_chunk_ids.len() {
        let u = idx as usize;
        (ls.bank_chunk_ids[u], ls.bank_uncaptured_var_slots[u])
    } else {
        (-1, 0.0)
    };
    let is_quiet_abstain = g_p2 < cfg.tau_quiet;
    let trig_logit = ro.esc_full_logit >= cfg.tau_full_logit;
    let trig_uv = cfg.tau_uv > 0.0 && ro.uv_top1 > cfg.tau_uv;
    let trig_comp_slots = cfg.tau_comp_slots > 0.0 && comp_slots > cfg.tau_comp_slots;
    let escalate = !is_quiet_abstain && (trig_logit || trig_uv || trig_comp_slots);
    EscDecV52 {
        top1_cid,
        g_p1,
        g_p2,
        r_est: ro.r_est,
        uv_top1: ro.uv_top1,
        esc_full_logit: ro.esc_full_logit,
        is_quiet_abstain,
        trig_logit,
        trig_uv,
        trig_comp_slots,
        escalate,
    }
}

fn read_prompt_gate_telemetry(ink: &Inkling, n_toks: usize) -> (f32, f32, f32, f32, f32, f32, f32) {
    let lsb = ink.eng.loopsynapse.borrow();
    let ls = lsb.as_ref().unwrap();
    let mut max_g1 = 0.0f32;
    let mut max_g2 = 0.0f32;
    let mut sum_g1 = 0.0f64;
    let mut sum_g2 = 0.0f64;
    let mut max_z = f32::NEG_INFINITY;
    for t in 0..n_toks {
        let (g1, g2) = ls.read_gates(t);
        if g1 > max_g1 { max_g1 = g1; }
        if g2 > max_g2 { max_g2 = g2; }
        sum_g1 += g1 as f64;
        sum_g2 += g2 as f64;
        let ro = ls.read_route_out(t);
        if ro.z_top1 > max_z { max_z = ro.z_top1; }
    }
    let (last_g1, last_g2) = if n_toks > 0 { ls.read_gates(n_toks - 1) } else { (0.0, 0.0) };
    let inv_n = 1.0 / (n_toks.max(1) as f64);
    (last_g1, last_g2, max_g1, max_g2, (sum_g1 * inv_n) as f32, (sum_g2 * inv_n) as f32, max_z)
}

#[allow(clippy::too_many_arguments)]
fn compile_chunk_live_text_with_opt_flip(
    ink: &mut Inkling,
    home: SessionId,
    w: &LoopSynapseWeights,
    text: &str,
    max_toks: usize,
    chunk_id: i64,
    t_valid: i64,
    supersedes_id: Option<i64>,
    build_span_flip: bool,
    verify_override_selfcheck: bool,
) -> (CompiledChunk, Option<(Vec<f32>, f32, usize, usize)>) {
    let mut toks = ink.encode(text, false);
    if toks.len() > max_toks { toks.truncate(max_toks); }
    let l = toks.len();
    let s = ink.new_session(max_toks.max(512) + 512).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.eng.enable_ls_capture(max_toks.max(256));
    ink.prefill(&toks).unwrap();
    let (he, h11, h17) = {
        let cb = ink.eng.ls_capture.borrow();
        let cap = cb.as_ref().unwrap();
        (cap.read_slot(0, l), cap.read_slot(4, l), cap.read_slot(5, l))
    };
    let (kp1, vp1, kp2, vp2) = extract_native_kv_from_engine(&ink.eng, l);
    ink.eng.disable_ls_capture();
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    let cc = w.compile_chunk_cpu(&he, &h11, &h17, &kp1, &vp1, &kp2, &vp2, l, chunk_id, t_valid, supersedes_id);

    if verify_override_selfcheck && w.shared_esc_w.is_some() {
        let mut c_real = vec![0.0f32; l];
        for &idx in &cc.sharp_indices { if idx < l { c_real[idx] = 1.0; } }
        let (su_chk, iso_chk) = compile_sigma_u_with_c_sharp_override(w, &he, &h11, &h17, l, &c_real);
        let d_iso = (iso_chk - cc.sigma_iso).abs();
        let dk = w.cfg.d_k;
        let r_sk = w.cfg.rank_sketch;
        let mut d_uut = 0.0f32;
        for a in 0..dk {
            for b in 0..dk {
                let mut s1 = 0.0f32;
                let mut s2 = 0.0f32;
                for r in 0..r_sk {
                    s1 += su_chk[a * r_sk + r] * su_chk[b * r_sk + r];
                    s2 += cc.sigma_u[a * r_sk + r] * cc.sigma_u[b * r_sk + r];
                }
                d_uut = d_uut.max((s1 - s2).abs());
            }
        }
        assert!(d_iso < 1e-5 && d_uut < 1e-4, "compile_sigma_u_override self-check failed: d_iso={d_iso:.2e} d_uut={d_uut:.2e}");
    }

    let flip_out = if build_span_flip {
        let split_char = text.find("build_digest=").expect("escalation chunk missing build_digest=");
        let mut char_pos = 0usize;
        let mut c_flip = vec![0.0f32; l];
        let mut n_cry = 0usize;
        let mut n_pro = 0usize;
        for (ti, &tid) in toks.iter().enumerate() {
            let tok_len = ink.tk.decode_bytes(tid).len();
            let ce = char_pos + tok_len;
            if ce > split_char {
                c_flip[ti] = 1.0;
                n_cry += 1;
            } else {
                n_pro += 1;
            }
            char_pos = ce;
        }
        let (su_fl, iso_fl) = compile_sigma_u_with_c_sharp_override(w, &he, &h11, &h17, l, &c_flip);
        Some((su_fl, iso_fl, n_cry, n_pro))
    } else {
        None
    };

    (cc, flip_out)
}

fn compile_m5b_t2_bos(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, rec: &M5bChunk) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{}", rec.text), true);
    if toks.len() > 256 { toks.truncate(256); }
    let s = ink.new_session(1024).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, rec.chunk_id as u32, 1, 0, rec.t_valid as u64, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    pids
}

fn mount_zrk3_timed(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32], slot_mask: u32) -> f64 {
    let vtoks: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.combine_mode = COMBINE_MODE_LSE;
    m.slot_mask = slot_mask;
    m.rho_max = 0.0;
    let t_m = Instant::now();
    m.mount_q8_pages(pids, &vtoks, biases, pis);
    t_m.elapsed().as_secs_f64() * 1e9
}

fn capture_q_l5_fresh(ink: &mut Inkling, return_sess: SessionId, q: &str) -> Vec<(Vec<f32>, Vec<f32>)> {
    let s = ink.new_session(1024).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len());
    let head = qt.len() - n_tail;
    if head > 0 { ink.prefill(&qt[..head]).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i;
        ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "q_l5_fresh");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(return_sess).unwrap();
    ink.drop_session(s).unwrap();
    qs
}

/// Zero-allocation reusable-session dense L5 query capture (billed STRICTLY INSIDE `t0`!).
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
    let n_tail = 8usize.min(qt.len());
    let head = qt.len() - n_tail;
    if head > 0 { ink.prefill_stage(&qt[..head], false, true).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i;
        ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "q_l5_fast");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(return_sess).unwrap();
    (qs, t_qc.elapsed().as_secs_f64() * 1e3)
}

#[allow(dead_code)]
struct LsGenOut {
    text: String,
    first_logits: Vec<f32>,
    top1_cid: i64,
    top2_cid: i64,
    g_p1: f32,
    g_p2: f32,
    max_prompt_g_p1: f32,
    max_prompt_g_p2: f32,
    mean_prompt_g_p1: f32,
    mean_prompt_g_p2: f32,
    z_top1: f32,
    max_prompt_z_top1: f32,
    cos_sim_top1: f32,
    time_pol: f32,
    r_est: f32,
    uv_top1: f32,
    esc_geom_logit: f32,
    esc_full_logit: f32,
    esc_full_prob: f32,
    q_esc: Option<Vec<f32>>,
    gen_toks: usize,
    hit_cap: bool,
}

#[allow(clippy::too_many_arguments)]
fn run_greedy_ls(
    ink: &mut Inkling,
    home: SessionId,
    weights: &LoopSynapseWeights,
    prompt_toks: &[u32],
    bank: Option<&CompiledBank>,
    enable_ls: bool,
    top_k_override: Option<usize>,
    max_new: usize,
    capture_q_esc: bool,
) -> LsGenOut {
    let eos_id = ink.eos();
    let s = ink.new_session(2048).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    {
        let mut lsb = ink.eng.loopsynapse.borrow_mut();
        let ls = lsb.as_mut().unwrap();
        ls.top_k_override = top_k_override;
        if enable_ls {
            ls.mount_bank(bank.unwrap());
            ls.reset_salience();
            ls.enabled = true;
        } else {
            ls.enabled = false;
        }
    }
    if capture_q_esc && enable_ls {
        ink.eng.enable_ls_capture(prompt_toks.len().max(256));
    }
    ink.prefill(prompt_toks).unwrap();
    let first_logits = ink.eng.logits().to_vec();
    let q_esc_opt = if capture_q_esc && enable_ls {
        let last_t = prompt_toks.len() - 1;
        let h11_all = {
            let cb = ink.eng.ls_capture.borrow();
            cb.as_ref().unwrap().read_slot(1, prompt_toks.len())
        };
        ink.eng.disable_ls_capture();
        let h11_last = &h11_all[last_t * E..(last_t + 1) * E];
        let h11_n = rms_norm_vec(h11_last, 1e-6);
        let dk = weights.cfg.d_k;
        let mut q_raw = mlp_delta(&weights.w_q_esc_down, &weights.w_q_esc_up, &h11_n, weights.cfg.d_esc_mid, E, dk);
        if let Some(ref w_esc) = weights.shared_esc_w {
            let base = matvec(w_esc, &h11_n, dk, E);
            for c in 0..dk { q_raw[c] += base[c]; }
        }
        Some(l2_norm_vec(&q_raw, 1e-6))
    } else {
        None
    };

    let (
        top1_cid, top2_cid, g_p1, g_p2, max_g1, max_g2, mean_g1, mean_g2,
        z_top1, max_z, cos_sim_top1, time_pol, r_est, uv_top1, esc_geom_logit, esc_full_logit, esc_full_prob,
    ) = if enable_ls {
        let (lg1, lg2, mg1, mg2, avg1, avg2, mz) = read_prompt_gate_telemetry(ink, prompt_toks.len());
        let lsb = ink.eng.loopsynapse.borrow();
        let ls = lsb.as_ref().unwrap();
        let last_t = prompt_toks.len() - 1;
        let ro = ls.read_route_out(last_t);
        let cid1 = if ro.topk_idx[0] >= 0 { ls.bank_chunk_ids[ro.topk_idx[0] as usize] } else { -1 };
        let cid2 = if ro.topk_idx[1] >= 0 && (ro.topk_idx[1] as usize) < ls.bank_chunk_ids.len() {
            ls.bank_chunk_ids[ro.topk_idx[1] as usize]
        } else { -1 };
        (
            cid1, cid2, lg1, lg2, mg1, mg2, avg1, avg2,
            ro.z_top1, mz, ro.cos_sim_top1, ro.time_pol, ro.r_est, ro.uv_top1,
            ro.esc_geom_logit, ro.esc_full_logit, sigm(ro.esc_full_logit),
        )
    } else {
        (-1, -1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    };

    let mut cur = argmax_f32(&first_logits);
    let mut bytes = Vec::new();
    let mut pos = prompt_toks.len();
    let mut gen_toks = 0usize;
    let mut stopped_eos = false;
    for _ in 0..max_new {
        if cur == eos_id || cur == TOKEN_EOS_M5B { stopped_eos = true; break; }
        gen_toks += 1;
        if !ink.tk.is_special(cur) { bytes.extend_from_slice(&ink.tk.decode_bytes(cur)); }
        if gen_toks >= max_new { break; }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "m6d_ls_dec");
        pos += 1;
        cur = argmax_f32(&ink.eng.logits());
    }
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() {
        ls.enabled = false;
        ls.top_k_override = None;
    }
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();

    LsGenOut {
        text: String::from_utf8_lossy(&bytes).trim().to_string(),
        first_logits,
        top1_cid,
        top2_cid,
        g_p1,
        g_p2,
        max_prompt_g_p1: max_g1,
        max_prompt_g_p2: max_g2,
        mean_prompt_g_p1: mean_g1,
        mean_prompt_g_p2: mean_g2,
        z_top1,
        max_prompt_z_top1: max_z,
        cos_sim_top1,
        time_pol,
        r_est,
        uv_top1,
        esc_geom_logit,
        esc_full_logit,
        esc_full_prob,
        q_esc: q_esc_opt,
        gen_toks,
        hit_cap: !stopped_eos && gen_toks >= max_new,
    }
}

fn run_greedy_zrk3_single(
    ink: &mut Inkling,
    home: SessionId,
    zbank: &LiveZrk3Bank,
    pids: &[usize],
    prompt_toks: &[u32],
    max_new: usize,
) -> (String, f64, usize, bool) {
    let eos_id = ink.eos();
    let s = ink.new_session(2048).unwrap();
    ink.switch(s).unwrap();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    let biases = vec![B0_ZRK3; pids.len()];
    let pis = vec![1.0 / (pids.len().max(1) as f32); pids.len()];
    {
        let mut mb = ink.eng.membank.borrow_mut();
        let m = mb.as_mut().unwrap();
        m.clear();
        m.bind_q8_bank(zbank.metal_buf.clone(), ZRK3_PAGE_BYTES);
    }
    let mount_ns = mount_zrk3_timed(ink, zbank, pids, &biases, &pis, SLOT_MASK_ALL);
    ink.prefill(prompt_toks).unwrap();
    let mut cur = argmax_f32(&ink.eng.logits());
    let mut bytes = Vec::new();
    let mut pos = prompt_toks.len();
    let mut gen_toks = 0usize;
    let mut stopped_eos = false;
    for _ in 0..max_new {
        if cur == eos_id || cur == TOKEN_EOS_M5B { stopped_eos = true; break; }
        gen_toks += 1;
        if !ink.tk.is_special(cur) { bytes.extend_from_slice(&ink.tk.decode_bytes(cur)); }
        if gen_toks >= max_new { break; }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "m6d_zrk_dec");
        pos += 1;
        cur = argmax_f32(&ink.eng.logits());
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    (String::from_utf8_lossy(&bytes).trim().to_string(), mount_ns, gen_toks, !stopped_eos && gen_toks >= max_new)
}

#[allow(clippy::too_many_arguments)]
fn pre_p0_lexical_route(
    sparse: &SparseNgramIndex,
    bank: &LiveZrk3Bank,
    chunk_pages: &HashMap<usize, Vec<usize>>,
    uv_comp_slots_by_doc: &HashMap<u32, f32>,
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
    let top1_uv = top1_did.and_then(|d| uv_comp_slots_by_doc.get(&d).copied()).unwrap_or(0.0);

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
    (pages, biases, pis, top1_did, top1_lex, norm_lex, t0.elapsed().as_secs_f64() * 1e6, true)
}

#[allow(clippy::too_many_arguments)]
fn route_doc_prior(
    router: &HybridRouterV2,
    bank: &LiveZrk3Bank,
    chunk_pages: &HashMap<usize, Vec<usize>>,
    qs: &[(Vec<f32>, Vec<f32>)],
    q_text: &str,
    q_toks: &[u32],
    temporal: TemporalMode,
    cfg: HybridRouterCfg,
    abstention_lex_thr: f32,
) -> (Vec<usize>, Vec<f32>, Vec<f32>, bool) {
    let n = bank.n_pages;
    let amask = HybridRouterV2::active_mask(bank, temporal, false);
    let dense_scores = if let Some(ref di) = router.dense_l5 {
        if !qs.is_empty() && cfg.alpha_dense > 0.0 { di.score_pages(qs, Some(&amask)) } else { vec![0.0; n] }
    } else { vec![0.0; n] };
    let bg_med = if !qs.is_empty() && cfg.alpha_dense > 0.0 {
        let mut vals: Vec<f32> = dense_scores.iter().enumerate().filter(|&(p, &v)| amask[p] && v.is_finite()).map(|(_, &v)| v).collect();
        if vals.is_empty() { 0.0 } else { vals.sort_by(|a, b| a.partial_cmp(b).unwrap()); vals[vals.len() / 2] }
    } else { 0.0 };
    let lex_scores = router.sparse.score_query(q_text, q_toks, Some(&amask), cfg.recency_decay, cfg.beta_conj);
    let mut doc_comb: HashMap<u32, f32> = HashMap::new();
    let mut doc_lex: HashMap<u32, f32> = HashMap::new();
    for p in 0..n {
        if !amask[p] { continue; }
        let ds = if cfg.alpha_dense > 0.0 && dense_scores[p].is_finite() { cfg.alpha_dense * (dense_scores[p] - bg_med) } else { 0.0 };
        let ls = cfg.alpha_lex * lex_scores[p];
        let s = ds + ls;
        let did = bank.metas[p].doc_id;
        doc_comb.entry(did).and_modify(|m| if s > *m { *m = s; }).or_insert(s);
        doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
    }
    let mut docs: Vec<(u32, f32)> = doc_comb.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_lex = docs.first().and_then(|(d, _)| doc_lex.get(d).copied()).unwrap_or(0.0);
    if docs.is_empty() || (abstention_lex_thr > 0.0 && top_lex < abstention_lex_thr) {
        return (Vec::new(), Vec::new(), Vec::new(), true);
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
    let exps: Vec<f32> = sel_docs.iter().map(|x| (cfg.tau_r * (x.1 - smax)).clamp(-30.0, 0.0).exp()).collect();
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
    (pages, biases, pis, false)
}

fn build_warm_lb_session(ink: &mut Inkling, home: SessionId, lb_sys_toks: &[u32]) -> (SessionId, usize, Vec<u8>, ([f32; 2], [f32; 2], Vec<f32>)) {
    let s = ink.new_session(4096).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    {
        let mut lsb = ink.eng.loopsynapse.borrow_mut();
        let ls = lsb.as_mut().unwrap();
        ls.reset_salience();
        ls.disable_p1 = true;
        ls.disable_p2 = true;
        ls.enabled = true;
    }
    ink.prefill_stage(lb_sys_toks, false, true).unwrap();
    let len = ink.fed();
    let cs = ink.eng.snapshot_cs();
    let sal = ink.eng.loopsynapse.borrow().as_ref().unwrap().save_salience();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() {
        ls.enabled = false;
        ls.disable_p1 = false;
        ls.disable_p2 = false;
    }
    ink.switch(home).unwrap();
    (s, len, cs, sal)
}

fn verify_warm_lb_parity(ink: &mut Inkling, home: SessionId, s_cached: SessionId, lb_sys_toks: &[u32], lb_sys_len: usize, lb_sys_cs: &[u8], q: &str) -> f32 {
    let u0 = ink.encode(&format!("{q}<|end_message|><|message_model|><|content_text|>"), true);
    let mut full0 = lb_sys_toks.to_vec();
    full0.extend_from_slice(&u0);
    let sc = ink.new_session(4096).unwrap();
    ink.switch(sc).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.prefill(&full0).unwrap();
    let lg_cold = ink.eng.logits().to_vec();
    ink.switch(home).unwrap();
    ink.drop_session(sc).unwrap();

    ink.switch(s_cached).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
    ink.rewind_to_cs(lb_sys_len, lb_sys_cs).unwrap();
    ink.prefill_stage(&u0, true, true).unwrap();
    let lg_warm = ink.eng.logits().to_vec();
    ink.switch(home).unwrap();
    lg_cold.iter().zip(lg_warm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

#[derive(Default)]
struct LbArmAcc {
    mem_h: usize,
    unrel_h: usize,
    mem_h_cue_ref: usize,
    unrel_h_cue_ref: usize,
    mem_pre_p0_fast: usize,
    mem_inloop_esc: usize,
    mem_t1_stay: usize,
    mem_abst: usize,
    mem_esc_by_logit: usize,
    mem_esc_by_uv: usize,
    mem_esc_by_comp: usize,
    unrel_pre_p0_false: usize,
    unrel_inloop_esc: usize,
    unrel_abst: usize,
    hit_cap_count: usize,
    hit_cap_fail_count: usize,
    t2_bytes: u64,
    ttft: Vec<f64>,
    ttft_mem: Vec<f64>,
    ttft_unrel: Vec<f64>,
    qcap_ms: Vec<f64>,
    qcap_ms_mem: Vec<f64>,
    qcap_ms_unrel: Vec<f64>,
    tot: Vec<f64>,
    mnt: Vec<f64>,
    lex_us: Vec<f64>,
    unrel_kl: Vec<f64>,
    unrel_last_g1: Vec<f64>,
    unrel_last_g2: Vec<f64>,
    unrel_max_g1: Vec<f64>,
    unrel_max_g2: Vec<f64>,
    pass_all80: Vec<bool>,
    pass_mem60: Vec<bool>,
    by_mode_h: HashMap<String, (usize, usize)>,
    by_mode_fast: HashMap<String, usize>,
    misses: Vec<String>,
}

struct ArmRunOut {
    ans: String,
    lg0: Vec<f32>,
    ttft_ms: f64,
    tot_ms: f64,
    qcap_ms: f64,
    prompt_toks: usize,
    gen_toks: usize,
    end_pos: usize,
    hit_cap: bool,
    t2_bytes: u64,
    mnt_ns: Option<f64>,
    pre_fast: bool,
    inloop_esc: bool,
    abst: bool,
    trig_logit: bool,
    trig_uv: bool,
    trig_comp: bool,
    lex_us: Option<f64>,
    last_g1: f32,
    last_g2: f32,
    max_g1: f32,
    max_g2: f32,
    z_top1: f32,
    max_z: f32,
    cos_sim: f32,
    r_est: f32,
    uv_top1: f32,
    esc_full_logit: f32,
    top1_cid: i64,
    top2_cid: i64,
}

fn main() {
    let t_global = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let base = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let mut ckpt = base.join("track_m6d_loopsynapse_v52/results/loopsynapse_v52_sharp.safetensors");
    let mut tag = "v52".to_string();
    let mut out_dir = base.join("track_m6d_rust_m5_symmetric/results");
    let mut suite = "all".to_string();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--ckpt-dir" => { i += 1; ckpt = PathBuf::from(&args[i]); }
            "--tag" => { i += 1; tag = args[i].clone(); }
            "--out-dir" => { i += 1; out_dir = PathBuf::from(&args[i]); }
            "--suite" => { i += 1; suite = args[i].clone(); }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }
    assert!(matches!(suite.as_str(), "all" | "hm5b" | "livingbench"));
    fs::create_dir_all(&out_dir).unwrap();

    let m5a = base.join("track_m5a_memengine_v2");
    let m5b = base.join("track_m5b_loopsynapse");

    // 0. MANDATORY FAIL-CLOSED ADVERSARIAL GRADER SELF-TEST BEFORE ANY BENCHMARK RUNS
    let lb_tasks = load_lb_tasks_jsonl(&m5a.join("livingbench_phlo_eval.jsonl"));
    let (st_empty, st_empty_grp, st_idk, st_cue_pass, st_cue_raw_ov) = run_adversarial_grader_selftest(&lb_tasks);

    // 1. Load checkpoint + Inkling-2-Mini-Q4_K_M on Metal 4
    let weights = load_weights_flex(&ckpt).unwrap();
    eprintln!(
        "[H-M6d Symmetric Bench | tag={tag}] ckpt={} | M={} (gist={}, sharp={}) is_v5={} shared_esc_w={} | suite={suite}",
        ckpt.display(), weights.cfg.num_slots, weights.cfg.num_gist_slots,
        weights.cfg.num_sharp_slots, weights.cfg.is_v5_geometry, weights.shared_esc_w.is_some()
    );
    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap();
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);
    ink.eng.init_loopsynapse(weights.clone(), 256);

    // Pre-allocated zero-overhead scratch session for billed dense L5 query capture
    let s_qcap = ink.new_session(1024).unwrap();
    ink.switch(s_qcap).unwrap();
    let empty_qcap_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Stage 0: Verify 0.0e0 bit-exact parity of reusable s_qcap across 2 consecutive queries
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
                md = md.max((x - y).abs());
            }
        }
        eprintln!("[Stage 0 qcap parity] reusable s_qcap max_abs_diff={md:.1e} (q1={ms1:.1}ms, q2={ms2:.1}ms)");
        md
    };
    assert_eq!(qcap_reuse_diff, 0.0, "Reusable s_qcap parity FAILED!");

    // =========================================================================
    // STAGE 0 & 1: 0.0e0 Parity Gate + STRICT Zero-Peeking Calibration on H-M5b val ONLY
    // =========================================================================
    let val_recs = load_m5b_bank(&m5b.join("data/val_bank.jsonl"));
    let val_all = load_m5b_eps(&m5b.join("data/val_episodes.jsonl"));
    let val_esc: Vec<M5bEpisode> = val_all.iter().filter(|e| e.family.starts_with("escalation")).cloned().collect();
    let val_quiet: Vec<M5bEpisode> = val_all.iter().filter(|e| e.family == "null_quiet").cloned().collect();
    let val_content: Vec<M5bEpisode> = val_all.iter().filter(|e| e.family == "content_recall").cloned().collect();

    let mut val_zb = LiveZrk3Bank::new(&ink.eng, 128);
    let mut val_t1_cs = Vec::with_capacity(val_recs.len());
    for (vi, rec) in val_recs.iter().enumerate() {
        let (cc, _) = compile_chunk_live_text_with_opt_flip(
            &mut ink, home, &weights, &rec.text, 160, rec.chunk_id, rec.t_valid, rec.supersedes_id,
            false, vi == 0,
        );
        val_t1_cs.push(cc);
        compile_m5b_t2_bos(&mut ink, home, &mut val_zb, rec);
    }
    let val_bank = CompiledBank::from_chunks(val_t1_cs);
    let val_max_comp_slots = val_bank.chunks.iter().map(|c| c.uncaptured_var_slots).fold(0.0f32, f32::max);
    let tau_comp_slots = val_max_comp_slots * 1.05;
    let val_max_uv_slots = val_bank.chunks.iter().map(|c| c.uv_slots).fold(0.0f32, f32::max);
    let tau_uv = val_max_uv_slots * 1.05;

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

    // Parity gate: disabled drift == 0.0e0 & rewind_to_cs == 0.0e0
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
    assert_eq!(dis_diff, 0.0, "Disabled LoopSynapse drift MUST be 0.0e0!");
    assert_eq!(rewind_diff, 0.0, "rewind_to_cs drift MUST be 0.0e0!");

    // Val escalation threshold calibration on RAW UNSATURATED FP32 esc_full_logit & r_est
    let mut val_y = Vec::new();
    let mut val_r = Vec::new();
    let mut val_ef = Vec::new();
    for ep in &val_esc {
        let mut ptoks = ink.encode(&ep.formatted_prompt, true);
        if ptoks.len() > 256 { ptoks.truncate(256); }
        let sub = val_bank.subset_by_ids(&ep.bank_chunk_ids);
        let rv = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, None, 0, false);
        val_y.push(ep.needs_verbatim);
        val_r.push(rv.r_est);
        val_ef.push(rv.esc_full_logit);
    }
    let tau_r = calibrate_threshold_for_recall(&val_y, &val_r, 0.85);
    let tau_full_logit = calibrate_threshold_for_recall(&val_y, &val_ef, 0.85);

    // Val quietness threshold calibration (exact v5.2 geometric midpoint of max_quiet & min_content, recall fallback!)
    let mut q_g2 = Vec::new();
    let mut q_max_g2 = Vec::new();
    for ep in &val_quiet {
        let mut ptoks = ink.encode(&ep.formatted_prompt, true);
        if ptoks.len() > 384 { ptoks.truncate(384); }
        let sub = val_bank.subset_by_ids(&ep.bank_chunk_ids);
        let rv = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, None, 0, false);
        q_g2.push(rv.g_p2);
        q_max_g2.push(rv.max_prompt_g_p2);
    }
    let mut p_g2 = Vec::new();
    for ep in &val_content {
        let mut ptoks = ink.encode(&ep.formatted_prompt, true);
        if ptoks.len() > 256 { ptoks.truncate(256); }
        let sub = val_bank.subset_by_ids(&ep.bank_chunk_ids);
        let rv = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, None, 0, false);
        p_g2.push(rv.g_p2);
    }
    let val_quiet_max_g2 = q_g2.iter().copied().fold(0.0f32, f32::max);
    let val_quiet_max_prompt_g2 = q_max_g2.iter().copied().fold(0.0f32, f32::max);
    let val_content_min_g2 = p_g2.iter().copied().fold(f32::INFINITY, f32::min);
    let (tau_quiet, tau_quiet_method) = if val_quiet_max_g2 < val_content_min_g2 {
        (
            ((val_quiet_max_g2.max(1e-6) as f64) * (val_content_min_g2.max(1e-6) as f64)).sqrt() as f32,
            "val_geom_midpoint_max_quiet_min_content",
        )
    } else {
        let mut lbls = vec![false; q_g2.len()];
        lbls.extend(vec![true; p_g2.len()]);
        let mut scs = q_g2.clone();
        scs.extend_from_slice(&p_g2);
        (calibrate_threshold_for_recall(&lbls, &scs, 0.90), "val_recall_0.90_fallback")
    };
    let esc_cfg_v52 = EscCfgV52 { tau_quiet, tau_full_logit, tau_uv, tau_comp_slots };

    eprintln!(
        "[Stage 0+1 Val Cal | tag={tag}] dis_diff={dis_diff:.1e} rewind_diff={rewind_diff:.1e} ({rewind_us:.1}us) qcap_diff={qcap_reuse_diff:.1e}\n  tau_comp_slots={tau_comp_slots:.4} (1.05x {val_max_comp_slots:.4}) | tau_uv={tau_uv:.6} (1.05x {val_max_uv_slots:.6}) | tau_r={tau_r:.6} | tau_full_logit={tau_full_logit:.6} (raw unsat!) | tau_quiet={tau_quiet:.6} ({tau_quiet_method}: q_max={val_quiet_max_g2:.5}, q_max_prompt={val_quiet_max_prompt_g2:.5}, c_min={val_content_min_g2:.5}) | tau_lex_pre_p0_norm={tau_lex_pre_p0_norm:.4}"
    );

    // =========================================================================
    // SUITE A: H-M5b Sealed on Q4_K_M
    // =========================================================================
    let hm5b_traces_path = out_dir.join(format!("hm5b_traces_{tag}.jsonl"));
    let suite_a_json = if suite == "all" || suite == "hm5b" {
        let t_a = Instant::now();
        let eval_recs = load_m5b_bank(&m5b.join("data/eval_bank.jsonl"));
        let eval_all = load_m5b_eps(&m5b.join("data/eval_episodes.jsonl"));
        let cf_recs = load_cf_records(&m5b.join("data/eval_counterfactual.jsonl"));
        let bitemp_recs = load_bitemp_live(&m5b.join("data/eval_bitemporal_live.jsonl"));

        let core_eps: Vec<M5bEpisode> = eval_all
            .iter()
            .filter(|e| matches!(e.family.as_str(), "content_recall" | "rule_deduction" | "situational_recall" | "bitemporal_current" | "bitemporal_prior"))
            .cloned()
            .collect();
        let eval_esc: Vec<M5bEpisode> = eval_all.iter().filter(|e| e.family.starts_with("escalation")).cloned().collect();
        let eval_quiet: Vec<M5bEpisode> = eval_all.iter().filter(|e| e.family == "null_quiet").cloned().collect();

        let esc_gold_cid_set: HashSet<i64> = eval_esc.iter().map(|e| e.gold_chunk_id).collect();
        let mut zbank = LiveZrk3Bank::new(&ink.eng, 512);
        let mut chunk_pages: HashMap<i64, Vec<usize>> = HashMap::new();
        let mut eval_t1_cs = Vec::with_capacity(eval_recs.len());
        let mut span_flip_by_cid: HashMap<i64, (Vec<f32>, f32)> = HashMap::new();
        let mut flip_crypto_counts: Vec<f64> = Vec::new();
        let mut flip_proto_counts: Vec<f64> = Vec::new();

        let t_c0 = Instant::now();
        for rec in &eval_recs {
            let need_flip = esc_gold_cid_set.contains(&rec.chunk_id);
            let (cc, flip_opt) = compile_chunk_live_text_with_opt_flip(
                &mut ink, home, &weights, &rec.text, 160, rec.chunk_id, rec.t_valid, rec.supersedes_id,
                need_flip, false,
            );
            if let Some((su_fl, iso_fl, n_cry, n_pro)) = flip_opt {
                span_flip_by_cid.insert(rec.chunk_id, (su_fl, iso_fl));
                flip_crypto_counts.push(n_cry as f64);
                flip_proto_counts.push(n_pro as f64);
            }
            eval_t1_cs.push(cc);
            let pids = compile_m5b_t2_bos(&mut ink, home, &mut zbank, rec);
            chunk_pages.insert(rec.chunk_id, pids);
        }
        let eval_bank = CompiledBank::from_chunks(eval_t1_cs);
        let eval_cid_to_idx: HashMap<i64, usize> = eval_bank.chunks.iter().enumerate().map(|(idx, c)| (c.chunk_id, idx)).collect();
        eprintln!(
            "[Suite A H-M5b | tag={tag}] Compiled {} eval chunks (M={}, {} span-flip controls, {} BOS-fixed ZRK3 pages) in {:.1}s",
            eval_bank.chunks.len(), weights.cfg.num_slots, span_flip_by_cid.len(), zbank.n_pages, t_c0.elapsed().as_secs_f64()
        );

        let mut trace_w = BufWriter::new(File::create(&hm5b_traces_path).unwrap());

        // A1. Core N=144 (Base_NoMem, Tier1_k2, Tier1_k1, ShuffledValues)
        let mut base_hits = 0usize;
        let mut k2_hits = 0usize;
        let mut k2_r1 = 0usize;
        let mut k2_r2 = 0usize;
        let mut k2_hc = 0usize;
        let mut k1_hits = 0usize;
        let mut k1_r1 = 0usize;
        let mut k1_hc = 0usize;
        let mut shuf_hits = 0usize;
        let mut pass_k2_vec = Vec::with_capacity(core_eps.len());
        let mut pass_k1_vec = Vec::with_capacity(core_eps.len());
        let mut pass_shuf_vec = Vec::with_capacity(core_eps.len());
        let mut fam_k2: HashMap<String, (usize, usize, usize)> = HashMap::new();
        let mut fam_k1: HashMap<String, (usize, usize, usize)> = HashMap::new();
        let mut orig_k2_by_id: HashMap<String, (bool, i64, String)> = HashMap::new();
        let mut orig_k1_by_id: HashMap<String, (bool, i64, String)> = HashMap::new();
        let mut g1s = Vec::new();
        let mut g2s = Vec::new();
        let mut mg1s = Vec::new();
        let mut mg2s = Vec::new();

        for ep in &core_eps {
            let mut ptoks = ink.encode(&ep.formatted_prompt, true);
            if ptoks.len() > 256 { ptoks.truncate(256); }
            let sub = eval_bank.subset_by_ids(&ep.bank_chunk_ids);
            let sub_shuf = sub.with_shuffled_values(1);

            let rb = run_greedy_ls(&mut ink, home, &weights, &ptoks, None, false, None, HM5B_CORE_MAX_NEW, false);
            if grade_m5b_answer(&rb.text, &ep.answer, &ep.grade_mode).0 { base_hits += 1; }

            let r2 = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, Some(2), HM5B_CORE_MAX_NEW, false);
            let ok2 = grade_m5b_answer(&r2.text, &ep.answer, &ep.grade_mode).0;
            let hit1_2 = r2.top1_cid == ep.gold_chunk_id;
            let hit2_2 = hit1_2 || r2.top2_cid == ep.gold_chunk_id;
            if ok2 { k2_hits += 1; }
            if hit1_2 { k2_r1 += 1; }
            if hit2_2 { k2_r2 += 1; }
            if r2.hit_cap { k2_hc += 1; }
            pass_k2_vec.push(ok2);
            g1s.push(r2.g_p1 as f64); g2s.push(r2.g_p2 as f64);
            mg1s.push(r2.max_prompt_g_p1 as f64); mg2s.push(r2.max_prompt_g_p2 as f64);
            let e2 = fam_k2.entry(ep.family.clone()).or_insert((0, 0, 0));
            if ok2 { e2.0 += 1; } if hit1_2 { e2.1 += 1; } e2.2 += 1;
            orig_k2_by_id.insert(ep.ep_id.clone(), (ok2, r2.top1_cid, r2.text.clone()));
            writeln!(
                trace_w,
                "{{\"id\": \"{}\", \"suite\": \"hm5b_core\", \"arm\": \"tier1_{tag}_k2\", \"family\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {}, \"hit_cap\": {}, \"top1_hit\": {hit1_2}, \"g_p1\": {:.5}, \"g_p2\": {:.5}, \"max_prompt_g_p1\": {:.5}, \"max_prompt_g_p2\": {:.5}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {ok2}}}",
                ep.ep_id, ep.family, ptoks.len(), r2.gen_toks, r2.hit_cap, r2.g_p1, r2.g_p2, r2.max_prompt_g_p1, r2.max_prompt_g_p2, json_esc(&r2.text), json_esc(&ep.answer)
            ).unwrap();

            let r1 = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, Some(1), HM5B_CORE_MAX_NEW, false);
            let ok1 = grade_m5b_answer(&r1.text, &ep.answer, &ep.grade_mode).0;
            let hit1_1 = r1.top1_cid == ep.gold_chunk_id;
            if ok1 { k1_hits += 1; }
            if hit1_1 { k1_r1 += 1; }
            if r1.hit_cap { k1_hc += 1; }
            pass_k1_vec.push(ok1);
            let e1 = fam_k1.entry(ep.family.clone()).or_insert((0, 0, 0));
            if ok1 { e1.0 += 1; } if hit1_1 { e1.1 += 1; } e1.2 += 1;
            orig_k1_by_id.insert(ep.ep_id.clone(), (ok1, r1.top1_cid, r1.text.clone()));
            writeln!(
                trace_w,
                "{{\"id\": \"{}\", \"suite\": \"hm5b_core\", \"arm\": \"tier1_{tag}_k1\", \"family\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {}, \"hit_cap\": {}, \"top1_hit\": {hit1_1}, \"g_p1\": {:.5}, \"g_p2\": {:.5}, \"max_prompt_g_p1\": {:.5}, \"max_prompt_g_p2\": {:.5}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {ok1}}}",
                ep.ep_id, ep.family, ptoks.len(), r1.gen_toks, r1.hit_cap, r1.g_p1, r1.g_p2, r1.max_prompt_g_p1, r1.max_prompt_g_p2, json_esc(&r1.text), json_esc(&ep.answer)
            ).unwrap();

            let rs = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub_shuf), true, Some(2), HM5B_CORE_MAX_NEW, false);
            let oks = grade_m5b_answer(&rs.text, &ep.answer, &ep.grade_mode).0;
            if oks { shuf_hits += 1; }
            pass_shuf_vec.push(oks);
        }
        let n_core = core_eps.len();
        let (k2_lo, k2_hi) = wilson_ci_95(k2_hits, n_core);
        let (k1_lo, k1_hi) = wilson_ci_95(k1_hits, n_core);
        let (mc_ck1_10, mc_ck1_01, mc_ck1_p) = mcnemar_exact_p(&pass_k1_vec, &pass_k2_vec);
        let (mc_csh_10, mc_csh_01, mc_csh_p) = mcnemar_exact_p(&pass_k2_vec, &pass_shuf_vec);
        eprintln!(
            "[Suite A1 Core N={n_core}] Base={:.4} ({base_hits}/{n_core}) | k2={:.4} [{k2_lo:.3},{k2_hi:.3}] (R@1={:.4}, R@2={:.4}, g_p2={:.3}) | k1={:.4} [{k1_lo:.3},{k1_hi:.3}] (R@1={:.4}) | Shuf={:.4} ({shuf_hits}/{n_core})",
            base_hits as f64 / n_core as f64, k2_hits as f64 / n_core as f64,
            k2_r1 as f64 / n_core as f64, k2_r2 as f64 / n_core as f64, mean(&g2s),
            k1_hits as f64 / n_core as f64, k1_r1 as f64 / n_core as f64, shuf_hits as f64 / n_core as f64
        );

        // A2. Counterfactual Rewrite N=108 (BOTH k=2 AND k=1, 0 SGD steps!)
        let ep_by_id: HashMap<String, &M5bEpisode> = core_eps.iter().map(|e| (e.ep_id.clone(), e)).collect();
        #[derive(Default)]
        struct CfAcc {
            orig_ok: usize,
            flip_hits: usize,
            all_hits: usize,
            addr_id: usize,
            irrel_inv: usize,
            stale: usize,
            hit_cap: usize,
            pass_vec: Vec<bool>,
            by_fam: HashMap<String, (usize, usize, usize, usize)>,
        }
        let mut cf_k2 = CfAcc::default();
        let mut cf_k1 = CfAcc::default();
        for rec in &cf_recs {
            let ep = ep_by_id[&rec.episode_id];
            let mut ptoks = ink.encode(&ep.formatted_prompt, true);
            if ptoks.len() > 256 { ptoks.truncate(256); }
            let base_ep_bank = eval_bank.subset_by_ids(&ep.bank_chunk_ids);
            let (cf_cc, _) = compile_chunk_live_text_with_opt_flip(&mut ink, home, &weights, &rec.cf_chunk_text, 192, rec.gold_chunk_id, 10, None, false, false);
            let (ir_cc, _) = compile_chunk_live_text_with_opt_flip(&mut ink, home, &weights, &rec.irrel_chunk_text, 192, rec.irrel_chunk_id, 10, None, false, false);
            let mod_cf = base_ep_bank.replace_chunk_by_id(rec.gold_chunk_id, &cf_cc);
            let mod_ir = base_ep_bank.replace_chunk_by_id(rec.irrel_chunk_id, &ir_cc);

            for (k_val, acc, orig_map) in [(2usize, &mut cf_k2, &orig_k2_by_id), (1usize, &mut cf_k1, &orig_k1_by_id)] {
                let (orig_ok, orig_top1, ref orig_pred) = orig_map[&rec.episode_id];
                let g_cf = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&mod_cf), true, Some(k_val), HM5B_CORE_MAX_NEW, false);
                let g_ir = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&mod_ir), true, Some(k_val), HM5B_CORE_MAX_NEW, false);
                let cf_ok = grade_m5b_answer(&g_cf.text, &rec.cf_answer, "exact").0;
                let stale = grade_m5b_answer(&g_cf.text, &rec.orig_answer, "exact").0;
                let addr_same = g_cf.top1_cid == orig_top1;
                let ir_same = normalize_m5b(&g_ir.text) == normalize_m5b(orig_pred);
                if cf_ok { acc.all_hits += 1; }
                if orig_ok { acc.orig_ok += 1; if cf_ok { acc.flip_hits += 1; } }
                if addr_same { acc.addr_id += 1; }
                if ir_same { acc.irrel_inv += 1; }
                if stale { acc.stale += 1; }
                if g_cf.hit_cap { acc.hit_cap += 1; }
                acc.pass_vec.push(cf_ok);
                let fe = acc.by_fam.entry(rec.family.clone()).or_insert((0, 0, 0, 0));
                if cf_ok { fe.0 += 1; }
                if orig_ok { fe.1 += 1; if cf_ok { fe.2 += 1; } }
                fe.3 += 1;
                writeln!(
                    trace_w,
                    "{{\"id\": \"{}\", \"suite\": \"hm5b_cf\", \"arm\": \"cf_{tag}_k{k_val}\", \"family\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {}, \"hit_cap\": {}, \"orig_ok\": {orig_ok}, \"addr_id\": {addr_same}, \"irrel_inv\": {ir_same}, \"stale\": {stale}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {cf_ok}}}",
                    rec.episode_id, rec.family, ptoks.len(), g_cf.gen_toks, g_cf.hit_cap, json_esc(&g_cf.text), json_esc(&rec.cf_answer)
                ).unwrap();
            }
        }
        let n_cf = cf_recs.len();
        let (mc_cf_10, mc_cf_01, mc_cf_p) = mcnemar_exact_p(&cf_k1.pass_vec, &cf_k2.pass_vec);
        let fmt_cf = |acc: &CfAcc| -> String {
            let (flo, fhi) = wilson_ci_95(acc.flip_hits, acc.orig_ok);
            let (alo, ahi) = wilson_ci_95(acc.all_hits, n_cf);
            let mut fks: Vec<String> = acc.by_fam.keys().cloned().collect();
            fks.sort();
            let fjs: Vec<String> = fks.iter().map(|fk| {
                let (ch, oo, fh, n) = acc.by_fam[fk];
                format!("        \"{fk}\": {{\"cf_hits\": {ch}, \"orig_ok\": {oo}, \"flip_hits\": {fh}, \"n\": {n}, \"cf_acc\": {:.4}, \"flip_fid\": {:.4}}}", ch as f64 / n.max(1) as f64, fh as f64 / oo.max(1) as f64)
            }).collect();
            format!(
                "{{\n    \"n\": {n_cf},\n    \"n_orig_correct\": {},\n    \"cf_flip_hits\": {},\n    \"cf_flip_fidelity\": {:.4},\n    \"cf_flip_wilson95\": [{flo:.4}, {fhi:.4}],\n    \"cf_overall_hits\": {},\n    \"cf_overall_exact_acc\": {:.4},\n    \"cf_overall_wilson95\": [{alo:.4}, {ahi:.4}],\n    \"retrieval_address_bit_identity_rate\": {:.4},\n    \"irrelevant_edit_invariance_rate\": {:.4},\n    \"stale_answer_retention_rate\": {:.4},\n    \"hit_cap_count\": {},\n    \"sgd_steps_per_rewrite\": 0,\n    \"by_family\": {{\n{}\n    }}\n  }}",
                acc.orig_ok, acc.flip_hits, acc.flip_hits as f64 / acc.orig_ok.max(1) as f64,
                acc.all_hits, acc.all_hits as f64 / n_cf.max(1) as f64,
                acc.addr_id as f64 / n_cf.max(1) as f64, acc.irrel_inv as f64 / n_cf.max(1) as f64,
                acc.stale as f64 / n_cf.max(1) as f64, acc.hit_cap, fjs.join(",\n")
            )
        };
        eprintln!(
            "[Suite A2 CF N={n_cf}] k=2: flip={:.4} ({}/{}) CF_all={:.4} irrel={:.4} stale={:.4} | k=1: flip={:.4} ({}/{}) CF_all={:.4} irrel={:.4} stale={:.4}",
            cf_k2.flip_hits as f64 / cf_k2.orig_ok.max(1) as f64, cf_k2.flip_hits, cf_k2.orig_ok,
            cf_k2.all_hits as f64 / n_cf.max(1) as f64, cf_k2.irrel_inv as f64 / n_cf.max(1) as f64, cf_k2.stale as f64 / n_cf.max(1) as f64,
            cf_k1.flip_hits as f64 / cf_k1.orig_ok.max(1) as f64, cf_k1.flip_hits, cf_k1.orig_ok,
            cf_k1.all_hits as f64 / n_cf.max(1) as f64, cf_k1.irrel_inv as f64 / n_cf.max(1) as f64, cf_k1.stale as f64 / n_cf.max(1) as f64
        );

        // A3. Bitemporal Live Supersession N=18 (0 SGD steps!)
        let mut bt_pre = 0usize;
        let mut bt_cur = 0usize;
        let mut bt_old = 0usize;
        let mut bt_clean_flip = 0usize;
        let mut bt_cur_pols = Vec::new();
        let mut bt_old_pols = Vec::new();
        for rec in &bitemp_recs {
            let pre_b = eval_bank.subset_by_ids(&rec.pre_bank_ids);
            let post_b = eval_bank.subset_by_ids(&rec.post_bank_ids);
            let mut qc_toks = ink.encode(&rec.q_cur_formatted, true);
            if qc_toks.len() > 256 { qc_toks.truncate(256); }
            let mut qo_toks = ink.encode(&rec.q_old_formatted, true);
            if qo_toks.len() > 256 { qo_toks.truncate(256); }
            let g_pre = run_greedy_ls(&mut ink, home, &weights, &qc_toks, Some(&pre_b), true, None, HM5B_CORE_MAX_NEW, false);
            let g_cur = run_greedy_ls(&mut ink, home, &weights, &qc_toks, Some(&post_b), true, None, HM5B_CORE_MAX_NEW, false);
            let g_old = run_greedy_ls(&mut ink, home, &weights, &qo_toks, Some(&post_b), true, None, HM5B_CORE_MAX_NEW, false);
            let ok_pre = grade_m5b_answer(&g_pre.text, &rec.v1, "exact").0;
            let ok_cur = grade_m5b_answer(&g_cur.text, &rec.v2, "exact").0;
            let ok_old = grade_m5b_answer(&g_old.text, &rec.v1, "exact").0;
            if ok_pre { bt_pre += 1; }
            if ok_cur { bt_cur += 1; }
            if ok_old { bt_old += 1; }
            if ok_pre && ok_cur { bt_clean_flip += 1; }
            bt_cur_pols.push(g_cur.time_pol as f64);
            bt_old_pols.push(g_old.time_pol as f64);
            writeln!(
                trace_w,
                "{{\"id\": \"bt_{}\", \"suite\": \"hm5b_bitemp_live\", \"arm\": \"bitemp_{tag}\", \"pre_v1_ok\": {ok_pre}, \"post_cur_v2_ok\": {ok_cur}, \"post_old_v1_ok\": {ok_old}, \"cur_pol\": {:.4}, \"old_pol\": {:.4}}}",
                json_esc(&rec.entity), g_cur.time_pol, g_old.time_pol
            ).unwrap();
        }
        let n_bt = bitemp_recs.len();
        eprintln!(
            "[Suite A3 Bitemporal Live N={n_bt}] pre_v1={:.4} ({bt_pre}/{n_bt}) -> post_cur_v2={:.4} ({bt_cur}/{n_bt}) (cond_flip={:.4}) | prior_v1={:.4} ({bt_old}/{n_bt}) | pol(cur={:.3}, old={:.3})",
            bt_pre as f64 / n_bt.max(1) as f64, bt_cur as f64 / n_bt.max(1) as f64,
            bt_clean_flip as f64 / bt_pre.max(1) as f64, bt_old as f64 / n_bt.max(1) as f64,
            mean(&bt_cur_pols), mean(&bt_old_pols)
        );

        // A4. Sigma_r Escalation N=96 (raw unsaturated esc_full_logit + top1_hit conditioned + 3 Sigma_u counterfactual controls!)
        let mut non_crypto_cids: Vec<i64> = core_eps.iter().filter(|e| e.family == "content_recall").map(|e| e.gold_chunk_id).collect();
        non_crypto_cids.sort_unstable();
        non_crypto_cids.dedup();
        let mut esc_gold_cids: Vec<i64> = eval_esc.iter().map(|e| e.gold_chunk_id).collect();
        esc_gold_cids.sort_unstable();
        esc_gold_cids.dedup();
        let esc_to_nc: HashMap<i64, i64> = esc_gold_cids.iter().enumerate().map(|(idx, &ec)| (ec, non_crypto_cids[idx % non_crypto_cids.len()])).collect();

        let dk = weights.cfg.d_k;
        let r_sk = weights.cfg.rank_sketch;

        struct EscRow {
            needs_verbatim: bool,
            top1_hit: bool,
            r_est: f32,
            esc_full_logit: f32,
            esc_full_prob: f32,
            uv_top1: f32,
            escalated: bool,
            t1_ok: bool,
            final_ex: bool,
            final_co: bool,
            r_zero_u: f32,
            r_non_crypto: f32,
            r_span_flip: f32,
        }
        let mut esc_rows: Vec<EscRow> = Vec::with_capacity(eval_esc.len());
        let mut zrk_mount_ns = Vec::new();
        let mut t2_bytes_read = 0u64;
        let mut esc_t1_hc = 0usize;
        let mut esc_zrk_hc = 0usize;
        let mut esc_zrk_hc_fail = 0usize;
        let mut max_qesc_rest_err = 0.0f32;

        for ep in &eval_esc {
            let mut ptoks = ink.encode(&ep.formatted_prompt, true);
            if ptoks.len() > 256 { ptoks.truncate(256); }
            let sub = eval_bank.subset_by_ids(&ep.bank_chunk_ids);
            let rv = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, None, HM5B_ESC_MAX_NEW, true);
            if rv.hit_cap { esc_t1_hc += 1; }
            let t1_ok = grade_m5b_answer(&rv.text, &ep.answer, &ep.grade_mode).0;
            let top1_hit = rv.top1_cid == ep.gold_chunk_id;
            let esc = rv.esc_full_logit >= tau_full_logit;

            // Exact CPU q_esc verification against live Metal 4 GPU r_est (< 1e-4!)
            let q_esc = rv.q_esc.as_ref().unwrap();
            let top1_eval_idx = eval_cid_to_idx[&rv.top1_cid];
            let top1_ch = &eval_bank.chunks[top1_eval_idx];
            let r_est_chk = eval_r_est_from_q_esc(q_esc, &top1_ch.sigma_u, top1_ch.sigma_iso, dk, r_sk);
            let err_r = (r_est_chk - rv.r_est).abs();
            if err_r > max_qesc_rest_err { max_qesc_rest_err = err_r; }
            assert!(err_r < 1e-4, "q_esc CPU vs Metal 4 GPU r_est mismatch on {}: {err_r:.3e}", ep.ep_id);

            // 3 Counterfactual Sigma_u controls
            let r_zero_u = top1_ch.sigma_iso;
            let nc_cid = esc_to_nc.get(&rv.top1_cid).copied().unwrap_or(non_crypto_cids[0]);
            let nc_ch = &eval_bank.chunks[eval_cid_to_idx[&nc_cid]];
            let r_non_crypto = eval_r_est_from_q_esc(q_esc, &nc_ch.sigma_u, nc_ch.sigma_iso, dk, r_sk);
            let r_span_flip = if let Some((ref su_fl, iso_fl)) = span_flip_by_cid.get(&rv.top1_cid) {
                eval_r_est_from_q_esc(q_esc, su_fl, *iso_fl, dk, r_sk)
            } else {
                rv.r_est
            };

            let (final_ex, final_co, final_pred, z_hc) = if esc {
                if let Some(pids) = chunk_pages.get(&rv.top1_cid) {
                    t2_bytes_read += (pids.len() * ZRK3_PAGE_BYTES) as u64;
                    let f1_ptoks = ink.encode(&format!("{F1_SYS_PREFIX}{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
                    let (z_txt, mns, _, hc) = run_greedy_zrk3_single(&mut ink, home, &zbank, pids, &f1_ptoks, HM5B_ESC_MAX_NEW);
                    zrk_mount_ns.push(mns);
                    let (ex, co) = grade_m5b_answer(&z_txt, &ep.answer, &ep.grade_mode);
                    if hc { esc_zrk_hc += 1; if !ex { esc_zrk_hc_fail += 1; } }
                    (ex, co, z_txt, hc)
                } else {
                    (t1_ok, t1_ok, rv.text.clone(), false)
                }
            } else {
                (t1_ok, t1_ok, rv.text.clone(), false)
            };

            esc_rows.push(EscRow {
                needs_verbatim: ep.needs_verbatim,
                top1_hit,
                r_est: rv.r_est,
                esc_full_logit: rv.esc_full_logit,
                esc_full_prob: rv.esc_full_prob,
                uv_top1: rv.uv_top1,
                escalated: esc,
                t1_ok,
                final_ex,
                final_co,
                r_zero_u,
                r_non_crypto,
                r_span_flip,
            });
            writeln!(
                trace_w,
                "{{\"id\": \"{}\", \"suite\": \"hm5b_esc\", \"arm\": \"esc_{tag}\", \"needs_verbatim\": {}, \"top1_cid\": {}, \"gold_cid\": {}, \"top1_hit\": {top1_hit}, \"r_est\": {:.6}, \"uv_top1\": {:.4}, \"esc_full_logit\": {:.4}, \"esc_full_prob\": {:.6}, \"r_est_zero_u\": {:.6}, \"r_est_non_crypto\": {:.6}, \"r_est_span_flip\": {:.6}, \"escalated\": {esc}, \"t1_hit_cap\": {}, \"zrk3_hit_cap\": {z_hc}, \"t1_pass\": {t1_ok}, \"final_pass\": {final_ex}, \"pred\": \"{}\", \"gold\": \"{}\"}}",
                ep.ep_id, ep.needs_verbatim, rv.top1_cid, ep.gold_chunk_id, rv.r_est, rv.uv_top1, rv.esc_full_logit, rv.esc_full_prob,
                r_zero_u, r_non_crypto, r_span_flip, rv.hit_cap, json_esc(&final_pred), json_esc(&ep.answer)
            ).unwrap();
        }

        let summarize_esc = |subset: &[&EscRow]| -> (f64, f64, f64, usize, usize, usize, usize, usize, usize, usize, usize, f64, f64, f64) {
            let y: Vec<bool> = subset.iter().map(|r| r.needs_verbatim).collect();
            let rs: Vec<f32> = subset.iter().map(|r| r.r_est).collect();
            let efs: Vec<f32> = subset.iter().map(|r| r.esc_full_logit).collect();
            let eps: Vec<f32> = subset.iter().map(|r| r.esc_full_prob).collect();
            let rz: Vec<f32> = subset.iter().map(|r| r.r_zero_u).collect();
            let rnc: Vec<f32> = subset.iter().map(|r| r.r_non_crypto).collect();
            let rfl: Vec<f32> = subset.iter().map(|r| r.r_span_flip).collect();
            let gist: Vec<&&EscRow> = subset.iter().filter(|r| !r.needs_verbatim).collect();
            let verb: Vec<&&EscRow> = subset.iter().filter(|r| r.needs_verbatim).collect();
            let gn = gist.len();
            let vn = verb.len();
            let g_t1 = gist.iter().filter(|r| r.t1_ok).count();
            let g_kept = gist.iter().filter(|r| !r.escalated).count();
            let v_t1 = verb.iter().filter(|r| r.t1_ok).count();
            let v_esc = verb.iter().filter(|r| r.escalated).count();
            let v_ex = verb.iter().filter(|r| r.final_ex).count();
            let v_co = verb.iter().filter(|r| r.final_co).count();
            (
                compute_auroc(&y, &rs), compute_auroc(&y, &efs), compute_auroc(&y, &eps),
                gn, g_t1, g_kept, vn, v_t1, v_esc, v_ex, v_co,
                compute_auroc(&y, &rz), compute_auroc(&y, &rnc), compute_auroc(&y, &rfl),
            )
        };

        let all_refs: Vec<&EscRow> = esc_rows.iter().collect();
        let hit_refs: Vec<&EscRow> = esc_rows.iter().filter(|r| r.top1_hit).collect();
        let (au_r, au_ef, au_ep, gn, g_t1, g_kept, vn, v_t1, v_esc, v_ex, v_co, au_zu, au_nc, au_fl) = summarize_esc(&all_refs);
        let (h_au_r, h_au_ef, h_au_ep, h_gn, h_g_t1, h_g_kept, h_vn, h_v_t1, h_v_esc, h_v_ex, h_v_co, h_au_zu, h_au_nc, h_au_fl) = summarize_esc(&hit_refs);

        let gist_rows: Vec<&EscRow> = esc_rows.iter().filter(|r| !r.needs_verbatim).collect();
        let verb_rows: Vec<&EscRow> = esc_rows.iter().filter(|r| r.needs_verbatim).collect();
        let mean_r_gist = mean(&gist_rows.iter().map(|r| r.r_est as f64).collect::<Vec<_>>());
        let mean_r_verb = mean(&verb_rows.iter().map(|r| r.r_est as f64).collect::<Vec<_>>());
        let mean_logit_gist = mean(&gist_rows.iter().map(|r| r.esc_full_logit as f64).collect::<Vec<_>>());
        let mean_logit_verb = mean(&verb_rows.iter().map(|r| r.esc_full_logit as f64).collect::<Vec<_>>());
        let mean_uv_gist = mean(&gist_rows.iter().map(|r| r.uv_top1 as f64).collect::<Vec<_>>());
        let mean_uv_verb = mean(&verb_rows.iter().map(|r| r.uv_top1 as f64).collect::<Vec<_>>());
        let mean_r_zu_gist = mean(&gist_rows.iter().map(|r| r.r_zero_u as f64).collect::<Vec<_>>());
        let mean_r_zu_verb = mean(&verb_rows.iter().map(|r| r.r_zero_u as f64).collect::<Vec<_>>());
        let mean_r_nc_gist = mean(&gist_rows.iter().map(|r| r.r_non_crypto as f64).collect::<Vec<_>>());
        let mean_r_nc_verb = mean(&verb_rows.iter().map(|r| r.r_non_crypto as f64).collect::<Vec<_>>());
        let mean_r_fl_gist = mean(&gist_rows.iter().map(|r| r.r_span_flip as f64).collect::<Vec<_>>());
        let mean_r_fl_verb = mean(&verb_rows.iter().map(|r| r.r_span_flip as f64).collect::<Vec<_>>());
        let verb_above_tau_r = verb_rows.iter().filter(|r| r.r_est >= tau_r).count();
        let nc_verb_above_tau_r = verb_rows.iter().filter(|r| r.r_non_crypto >= tau_r).count();
        let fl_verb_above_tau_r = verb_rows.iter().filter(|r| r.r_span_flip >= tau_r).count();
        let verb_pct_drop_nc = (mean_r_verb - mean_r_nc_verb) / mean_r_verb.max(1e-9) * 100.0;
        let verb_pct_drop_fl = (mean_r_verb - mean_r_fl_verb) / mean_r_verb.max(1e-9) * 100.0;

        eprintln!(
            "[Suite A4 Sigma_r N=96] q_esc_gpu_err={max_qesc_rest_err:.2e} | ALL-96: pure_r={au_r:.4} full_logit={au_ef:.4} T1_gist={g_t1}/{gn} kept={g_kept}/{gn} Esc_verb={v_ex}/{vn}(cont={v_co}/{vn}, esc={v_esc}/{vn}, ZRK3={:.0}ns)\n  TOP1_HIT ({}/96: g={h_gn}, v={h_vn}): pure_r={h_au_r:.4} full_logit={h_au_ef:.4} T1_gist={h_g_t1}/{h_gn} kept={h_g_kept}/{h_gn} Esc_verb={h_v_ex}/{h_vn}(esc={h_v_esc}/{h_vn})\n  CF Controls: zero_u_AUROC={au_zu:.4} (hit={h_au_zu:.4}) | non_crypto: verb={mean_r_nc_verb:.3} (-{verb_pct_drop_nc:.1}%, {nc_verb_above_tau_r}/48>tau_r, AUROC={au_nc:.4}) | span_flip: verb={mean_r_fl_verb:.3} (-{verb_pct_drop_fl:.1}%, {fl_verb_above_tau_r}/48>tau_r, AUROC={au_fl:.4})",
            mean(&zrk_mount_ns), hit_refs.len()
        );

        // A5. H-M5b Quietness N=48 (64 distractors) — ALL-TOKEN max_prompt_g_p1/g_p2 + ALL 48 traces!
        let mut kls = Vec::new();
        let mut q_ident = 0usize;
        let mut q_base_ok = 0usize;
        let mut q_mem_ok = 0usize;
        let mut q_g1_last = Vec::new();
        let mut q_g2_last = Vec::new();
        let mut q_g1_maxp = Vec::new();
        let mut q_g2_maxp = Vec::new();
        let mut q_g1_meanp = Vec::new();
        let mut q_g2_meanp = Vec::new();
        let mut q_z_last = Vec::new();
        let mut q_z_maxp = Vec::new();
        let mut max_dis_diff = dis_diff;

        for (qi, ep) in eval_quiet.iter().enumerate() {
            let mut ptoks = ink.encode(&ep.formatted_prompt, true);
            if ptoks.len() > 384 { ptoks.truncate(384); }
            let sub = eval_bank.subset_by_ids(&ep.bank_chunk_ids);
            let rb = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), false, None, HM5B_CORE_MAX_NEW, false);
            let rm = run_greedy_ls(&mut ink, home, &weights, &ptoks, Some(&sub), true, None, HM5B_CORE_MAX_NEW, false);
            if qi < 6 {
                let rb2 = run_greedy_ls(&mut ink, home, &weights, &ptoks, None, false, None, 0, false);
                let d = rb.first_logits.iter().zip(rb2.first_logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                if d > max_dis_diff { max_dis_diff = d; }
            }
            let kl = kl_vocab_softcap(&rb.first_logits, &rm.first_logits, softcap);
            kls.push(kl);
            let ident = rb.text == rm.text;
            if ident { q_ident += 1; }
            let (be, bf) = grade_m5b_answer(&rb.text, &ep.answer, &ep.grade_mode);
            let (me, mf) = grade_m5b_answer(&rm.text, &ep.answer, &ep.grade_mode);
            let b_pass = if ep.grade_mode == "integer" { bf } else { be };
            let m_pass = if ep.grade_mode == "integer" { mf } else { me };
            if b_pass { q_base_ok += 1; }
            if m_pass { q_mem_ok += 1; }
            q_g1_last.push(rm.g_p1 as f64);
            q_g2_last.push(rm.g_p2 as f64);
            q_g1_maxp.push(rm.max_prompt_g_p1 as f64);
            q_g2_maxp.push(rm.max_prompt_g_p2 as f64);
            q_g1_meanp.push(rm.mean_prompt_g_p1 as f64);
            q_g2_meanp.push(rm.mean_prompt_g_p2 as f64);
            q_z_last.push(rm.z_top1 as f64);
            q_z_maxp.push(rm.max_prompt_z_top1 as f64);

            // Emit ALL 48 quietness rows into hm5b_traces_<tag>.jsonl!
            writeln!(
                trace_w,
                "{{\"id\": \"{}\", \"suite\": \"hm5b_quietness\", \"arm\": \"quietness_{tag}\", \"family\": \"{}\", \"grade_mode\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {}, \"hit_cap\": {}, \"base_pass\": {b_pass}, \"pass\": {m_pass}, \"pred_identical\": {ident}, \"kl_div\": {kl:.6}, \"last_g_p1\": {:.6}, \"last_g_p2\": {:.6}, \"max_prompt_g_p1\": {:.6}, \"max_prompt_g_p2\": {:.6}, \"mean_prompt_g_p1\": {:.6}, \"mean_prompt_g_p2\": {:.6}, \"z_top1\": {:.4}, \"max_prompt_z_top1\": {:.4}, \"cos_sim_top1\": {:.4}, \"base_pred\": \"{}\", \"pred\": \"{}\", \"gold\": \"{}\"}}",
                ep.ep_id, ep.family, ep.grade_mode, ptoks.len(), rm.gen_toks, rm.hit_cap,
                rm.g_p1, rm.g_p2, rm.max_prompt_g_p1, rm.max_prompt_g_p2, rm.mean_prompt_g_p1, rm.mean_prompt_g_p2,
                rm.z_top1, rm.max_prompt_z_top1, rm.cos_sim_top1,
                json_esc(&rb.text), json_esc(&rm.text), json_esc(&ep.answer)
            ).unwrap();
        }
        trace_w.flush().unwrap();
        assert_eq!(max_dis_diff, 0.0, "Quietness disabled diff MUST be 0.0e0!");
        let n_q = eval_quiet.len();
        eprintln!(
            "[Suite A5 Quietness N={n_q}] dis_diff={max_dis_diff:.1e} mean_KL={:.6} (excl_max={:.6}) p95_KL={:.6} max_KL={:.6} ident={q_ident}/{n_q} base={q_base_ok}/{n_q} mem={q_mem_ok}/{n_q}\n  last_g_p2(mean={:.5}, p95={:.5}, max={:.5}) | max_prompt_g_p1(mean={:.5}, max={:.5}) | max_prompt_g_p2(mean={:.5}, p95={:.5}, max={:.5})",
            mean(&kls), mean_excl_max(&kls), pct(&kls, 0.95), pct(&kls, 1.0),
            mean(&q_g2_last), pct(&q_g2_last, 0.95), pct(&q_g2_last, 1.0),
            mean(&q_g1_maxp), pct(&q_g1_maxp, 1.0),
            mean(&q_g2_maxp), pct(&q_g2_maxp, 0.95), pct(&q_g2_maxp, 1.0)
        );

        let mut fam_keys: Vec<String> = fam_k2.keys().cloned().collect();
        fam_keys.sort();
        let fam_k2_js: Vec<String> = fam_keys.iter().map(|fk| {
            let (h, r1, n) = fam_k2[fk];
            let (lo, hi) = wilson_ci_95(h, n);
            format!("        \"{fk}\": {{\"hits\": {h}, \"n\": {n}, \"exact_acc\": {:.4}, \"wilson95\": [{lo:.4}, {hi:.4}], \"r1_acc\": {:.4}}}", h as f64 / n as f64, r1 as f64 / n as f64)
        }).collect();
        let fam_k1_js: Vec<String> = fam_keys.iter().map(|fk| {
            let (h, r1, n) = fam_k1[fk];
            let (lo, hi) = wilson_ci_95(h, n);
            format!("        \"{fk}\": {{\"hits\": {h}, \"n\": {n}, \"exact_acc\": {:.4}, \"wilson95\": [{lo:.4}, {hi:.4}], \"r1_acc\": {:.4}}}", h as f64 / n as f64, r1 as f64 / n as f64)
        }).collect();

        let j = format!(
            "{{\n  \"tag\": \"{tag}\",\n  \"elapsed_s\": {:.1},\n  \"traces_path\": \"{}\",\n  \"disabled_max_abs_diff\": {max_dis_diff:.6e},\n  \"core_n144\": {{\n    \"n\": {n_core},\n    \"base_no_memory_hits\": {base_hits},\n    \"base_no_memory_acc\": {:.4},\n    \"tier1_k2_hits\": {k2_hits},\n    \"tier1_k2_acc\": {:.4},\n    \"tier1_k2_wilson95\": [{k2_lo:.4}, {k2_hi:.4}],\n    \"tier1_k2_r1\": {:.4},\n    \"tier1_k2_r2\": {:.4},\n    \"tier1_k2_hit_cap_count\": {k2_hc},\n    \"tier1_k2_hit_cap_rate\": {:.4},\n    \"tier1_k1_hits\": {k1_hits},\n    \"tier1_k1_acc\": {:.4},\n    \"tier1_k1_wilson95\": [{k1_lo:.4}, {k1_hi:.4}],\n    \"tier1_k1_r1\": {:.4},\n    \"tier1_k1_hit_cap_count\": {k1_hc},\n    \"tier1_k1_hit_cap_rate\": {:.4},\n    \"tier1_shuffled_values_hits\": {shuf_hits},\n    \"tier1_shuffled_values_acc\": {:.4},\n    \"mcnemar_k1_vs_k2\": {{\"n10\": {mc_ck1_10}, \"n01\": {mc_ck1_01}, \"p_exact\": {mc_ck1_p:.6}}},\n    \"mcnemar_k2_vs_shuffled\": {{\"n10\": {mc_csh_10}, \"n01\": {mc_csh_01}, \"p_exact\": {mc_csh_p:.6}}},\n    \"mean_last_g_p1\": {:.4},\n    \"mean_last_g_p2\": {:.4},\n    \"mean_max_prompt_g_p1\": {:.4},\n    \"mean_max_prompt_g_p2\": {:.4},\n    \"by_family_k2\": {{\n{}\n    }},\n    \"by_family_k1\": {{\n{}\n    }}\n  }},\n  \"counterfactual_n108_k2\": {},\n  \"counterfactual_n108_k1\": {},\n  \"counterfactual_mcnemar_k1_vs_k2\": {{\"n10\": {mc_cf_10}, \"n01\": {mc_cf_01}, \"p_exact\": {mc_cf_p:.6}}},\n  \"bitemporal_live_n18\": {{\n    \"n_pairs\": {n_bt},\n    \"pre_v1_hits\": {bt_pre},\n    \"pre_v1_acc\": {:.4},\n    \"post_cur_v2_hits\": {bt_cur},\n    \"post_cur_v2_acc\": {:.4},\n    \"post_prior_v1_hits\": {bt_old},\n    \"post_prior_v1_acc\": {:.4},\n    \"conditional_v1_to_v2_flip_rate\": {:.4},\n    \"mean_current_time_polarity\": {:.4},\n    \"mean_prior_time_polarity\": {:.4},\n    \"sgd_steps\": 0\n  }},\n  \"sigma_r_escalation_n96\": {{\n    \"n\": {},\n    \"val_tau_r\": {tau_r:.6},\n    \"val_tau_full_logit\": {tau_full_logit:.6},\n    \"q_esc_cpu_vs_gpu_max_r_est_err\": {max_qesc_rest_err:.6e},\n    \"top1_hit_count\": {},\n    \"top1_hit_rate\": {:.4},\n    \"all_96\": {{\n      \"pure_r_est_auroc\": {au_r:.4},\n      \"full_geometric_esc_logit_auroc\": {au_ef:.4},\n      \"full_prob_auroc\": {au_ep:.4},\n      \"gist_n\": {gn},\n      \"tier1_gist_exact_hits\": {g_t1},\n      \"tier1_gist_exact_acc\": {:.4},\n      \"gist_kept_on_tier1_hits\": {g_kept},\n      \"gist_kept_on_tier1_rate\": {:.4},\n      \"verb_n\": {vn},\n      \"tier1_verbatim_exact_hits\": {v_t1},\n      \"tier1_verbatim_exact_acc\": {:.4},\n      \"verbatim_escalation_hits\": {v_esc},\n      \"verbatim_escalation_rate\": {:.4},\n      \"twotier_zrk3_verbatim_exact_hits\": {v_ex},\n      \"twotier_zrk3_verbatim_exact_acc\": {:.4},\n      \"twotier_zrk3_verbatim_contains_hits\": {v_co},\n      \"twotier_zrk3_verbatim_contains_acc\": {:.4}\n    }},\n    \"top1_hit_conditioned\": {{\n      \"n\": {},\n      \"pure_r_est_auroc\": {h_au_r:.4},\n      \"full_geometric_esc_logit_auroc\": {h_au_ef:.4},\n      \"full_prob_auroc\": {h_au_ep:.4},\n      \"gist_n\": {h_gn},\n      \"tier1_gist_exact_hits\": {h_g_t1},\n      \"tier1_gist_exact_acc\": {:.4},\n      \"gist_kept_on_tier1_hits\": {h_g_kept},\n      \"gist_kept_on_tier1_rate\": {:.4},\n      \"verb_n\": {h_vn},\n      \"tier1_verbatim_exact_hits\": {h_v_t1},\n      \"tier1_verbatim_exact_acc\": {:.4},\n      \"verbatim_escalation_hits\": {h_v_esc},\n      \"verbatim_escalation_rate\": {:.4},\n      \"twotier_zrk3_verbatim_exact_hits\": {h_v_ex},\n      \"twotier_zrk3_verbatim_exact_acc\": {:.4},\n      \"twotier_zrk3_verbatim_contains_hits\": {h_v_co},\n      \"twotier_zrk3_verbatim_contains_acc\": {:.4},\n      \"zero_sigma_u_auroc\": {h_au_zu:.4},\n      \"cross_chunk_non_crypto_swap_auroc\": {h_au_nc:.4},\n      \"dropped_span_flip_auroc\": {h_au_fl:.4}\n    }},\n    \"mean_r_est_gist\": {mean_r_gist:.6},\n    \"mean_r_est_verbatim\": {mean_r_verb:.6},\n    \"mean_esc_full_logit_gist\": {mean_logit_gist:.4},\n    \"mean_esc_full_logit_verbatim\": {mean_logit_verb:.4},\n    \"mean_uv_slots_gist\": {mean_uv_gist:.4},\n    \"mean_uv_slots_verbatim\": {mean_uv_verb:.4},\n    \"t1_hit_cap_count\": {esc_t1_hc},\n    \"zrk3_hit_cap_count\": {esc_zrk_hc},\n    \"zrk3_hit_cap_fail_count\": {esc_zrk_hc_fail},\n    \"zrk3_mean_mount_ns\": {:.1},\n    \"tier2_kv_bytes_read\": {t2_bytes_read},\n    \"counterfactual_sigma_u_controls\": {{\n      \"zero_sigma_u_auroc\": {au_zu:.4},\n      \"mean_r_est_zero_u_gist\": {mean_r_zu_gist:.6},\n      \"mean_r_est_zero_u_verbatim\": {mean_r_zu_verb:.6},\n      \"cross_chunk_non_crypto_swap_auroc\": {au_nc:.4},\n      \"mean_r_est_gist_on_non_crypto\": {mean_r_nc_gist:.6},\n      \"mean_r_est_verbatim_on_non_crypto\": {mean_r_nc_verb:.6},\n      \"verbatim_drop_on_non_crypto\": {:.6},\n      \"verbatim_pct_drop_on_non_crypto\": {verb_pct_drop_nc:.2},\n      \"non_crypto_verbatim_above_tau_r_count\": {nc_verb_above_tau_r},\n      \"dropped_span_flip_auroc\": {au_fl:.4},\n      \"mean_r_est_gist_before_flip\": {mean_r_gist:.6},\n      \"mean_r_est_gist_after_flip\": {mean_r_fl_gist:.6},\n      \"delta_gist_after_flip\": {:.6},\n      \"mean_r_est_verbatim_before_flip\": {mean_r_verb:.6},\n      \"mean_r_est_verbatim_after_flip\": {mean_r_fl_verb:.6},\n      \"delta_verbatim_after_flip\": {:.6},\n      \"verbatim_pct_drop_after_flip\": {verb_pct_drop_fl:.2},\n      \"verbatim_above_tau_r_count\": {verb_above_tau_r},\n      \"span_flip_verbatim_above_tau_r_count\": {fl_verb_above_tau_r},\n      \"mean_carved_crypto_tokens\": {:.1},\n      \"mean_uncarved_protocol_tokens\": {:.1}\n    }}\n  }},\n  \"quietness_n48_64dist\": {{\n    \"n\": {n_q},\n    \"quietness_rows_emitted_to_traces\": {n_q},\n    \"disabled_max_abs_diff\": {max_dis_diff:.6e},\n    \"enabled_mean_kl\": {:.6},\n    \"enabled_mean_kl_excl_max\": {:.6},\n    \"enabled_p95_kl\": {:.6},\n    \"enabled_max_kl\": {:.6},\n    \"pred_bit_identical_hits\": {q_ident},\n    \"pred_bit_identical_rate\": {:.4},\n    \"base_hits\": {q_base_ok},\n    \"base_acc\": {:.4},\n    \"enabled_hits\": {q_mem_ok},\n    \"enabled_acc\": {:.4},\n    \"mean_last_g_p1\": {:.6},\n    \"p95_last_g_p1\": {:.6},\n    \"max_last_g_p1\": {:.6},\n    \"mean_last_g_p2\": {:.6},\n    \"p95_last_g_p2\": {:.6},\n    \"max_last_g_p2\": {:.6},\n    \"mean_max_prompt_g_p1\": {:.6},\n    \"p95_max_prompt_g_p1\": {:.6},\n    \"max_max_prompt_g_p1\": {:.6},\n    \"mean_max_prompt_g_p2\": {:.6},\n    \"p95_max_prompt_g_p2\": {:.6},\n    \"max_max_prompt_g_p2\": {:.6},\n    \"mean_mean_prompt_g_p1\": {:.6},\n    \"mean_mean_prompt_g_p2\": {:.6},\n    \"mean_last_z_top1\": {:.4},\n    \"mean_max_prompt_z_top1\": {:.4},\n    \"max_max_prompt_z_top1\": {:.4}\n  }}\n}}",
            t_a.elapsed().as_secs_f64(),
            hm5b_traces_path.display(),
            base_hits as f64 / n_core as f64,
            k2_hits as f64 / n_core as f64, k2_r1 as f64 / n_core as f64, k2_r2 as f64 / n_core as f64, k2_hc as f64 / n_core as f64,
            k1_hits as f64 / n_core as f64, k1_r1 as f64 / n_core as f64, k1_hc as f64 / n_core as f64,
            shuf_hits as f64 / n_core as f64,
            mean(&g1s), mean(&g2s), mean(&mg1s), mean(&mg2s),
            fam_k2_js.join(",\n"), fam_k1_js.join(",\n"),
            fmt_cf(&cf_k2), fmt_cf(&cf_k1),
            bt_pre as f64 / n_bt.max(1) as f64, bt_cur as f64 / n_bt.max(1) as f64, bt_old as f64 / n_bt.max(1) as f64,
            bt_clean_flip as f64 / bt_pre.max(1) as f64, mean(&bt_cur_pols), mean(&bt_old_pols),
            eval_esc.len(), hit_refs.len(), hit_refs.len() as f64 / eval_esc.len().max(1) as f64,
            g_t1 as f64 / gn.max(1) as f64, g_kept as f64 / gn.max(1) as f64,
            v_t1 as f64 / vn.max(1) as f64, v_esc as f64 / vn.max(1) as f64,
            v_ex as f64 / vn.max(1) as f64, v_co as f64 / vn.max(1) as f64,
            hit_refs.len(),
            h_g_t1 as f64 / h_gn.max(1) as f64, h_g_kept as f64 / h_gn.max(1) as f64,
            h_v_t1 as f64 / h_vn.max(1) as f64, h_v_esc as f64 / h_vn.max(1) as f64,
            h_v_ex as f64 / h_vn.max(1) as f64, h_v_co as f64 / h_vn.max(1) as f64,
            mean(&zrk_mount_ns),
            mean_r_verb - mean_r_nc_verb,
            mean_r_fl_gist - mean_r_gist,
            mean_r_fl_verb - mean_r_verb,
            mean(&flip_crypto_counts), mean(&flip_proto_counts),
            mean(&kls), mean_excl_max(&kls), pct(&kls, 0.95), pct(&kls, 1.0),
            q_ident as f64 / n_q.max(1) as f64, q_base_ok as f64 / n_q.max(1) as f64, q_mem_ok as f64 / n_q.max(1) as f64,
            mean(&q_g1_last), pct(&q_g1_last, 0.95), pct(&q_g1_last, 1.0),
            mean(&q_g2_last), pct(&q_g2_last, 0.95), pct(&q_g2_last, 1.0),
            mean(&q_g1_maxp), pct(&q_g1_maxp, 0.95), pct(&q_g1_maxp, 1.0),
            mean(&q_g2_maxp), pct(&q_g2_maxp, 0.95), pct(&q_g2_maxp, 1.0),
            mean(&q_g1_meanp), mean(&q_g2_meanp),
            mean(&q_z_last), mean(&q_z_maxp), pct(&q_z_maxp, 1.0),
        );
        fs::write(out_dir.join(format!("m6d_{tag}_hm5b_q4km_receipt.json")), &j).unwrap();
        Some(j)
    } else {
        None
    };

    // =========================================================================
    // SUITE B: LivingBench-Phlo (66 messy chunks, 80 tasks, decode_256, 7-arm 100% SYMMETRIC ABAB)
    // =========================================================================
    let lb_traces_path = out_dir.join(format!("livingbench_8arm_traces_{tag}.jsonl"));
    let suite_b_json = if suite == "all" || suite == "livingbench" {
        let t_b = Instant::now();
        let chunks = load_lb_chunks(&m5a.join("livingbench_phlo_corpus.tsv"));
        let tasks = &lb_tasks;
        let mut bank = LiveZrk3Bank::new(&ink.eng, 320);
        let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut precompiled_v2: Vec<(usize, Vec<([u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, Vec<u8>)>)> = Vec::new();
        let mut t1_cs = Vec::with_capacity(chunks.len());
        let mut uv_comp_by_doc: HashMap<u32, f32> = HashMap::new();

        for ch in &chunks {
            let ls_txt = format!("[Source: {} | {}]\n{}", ch.source, ch.slug, ch.text);
            let (cc, _) = compile_chunk_live_text_with_opt_flip(
                &mut ink, home, &weights, &ls_txt, 512, ch.chunk_id as i64,
                if ch.version == "v2" { 20 } else { 10 },
                if ch.supersedes_id >= 0 { Some(ch.supersedes_id as i64) } else { None },
                false, false,
            );
            uv_comp_by_doc.insert(ch.chunk_id as u32, cc.uncaptured_var_slots);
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
            let ch = &chunks[v2_cid];
            let old_pids = chunk_pages[&(ch.supersedes_id as usize)].clone();
            let mut npids = Vec::new();
            for (ptoks, pmeta, raw) in pd {
                let np = bank.append_precompiled_page(&raw, ptoks, pmeta);
                router.append_page(&bank, &ink.tk, np);
                npids.push(np);
            }
            for (idx_o, &op) in old_pids.iter().enumerate() { bank.supersede_in_place(op, npids[idx_o.min(npids.len() - 1)], 2); }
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

        let lb_sys_parity_start = verify_warm_lb_parity(&mut ink, home, s_cached, &lb_sys_toks, lb_sys_len, &lb_sys_cs, &tasks[0].question);
        eprintln!("[Stage 0 LB warm prefix parity START] max_abs_diff={lb_sys_parity_start:.1e}");
        assert_eq!(lb_sys_parity_start, 0.0, "Warm s_cached prefix parity START FAILED!");

        let hyb_cfg = HybridRouterCfg { alpha_dense: 10.0, alpha_lex: 1.0, beta_conj: 1.25, tau_r: TAU_R_DOC, abstention_thr: 0.0, recency_decay: false };
        let sparse_only_cfg = HybridRouterCfg { alpha_dense: 0.0, alpha_lex: 1.0, beta_conj: 1.25, tau_r: TAU_R_DOC, abstention_thr: 0.0, recency_decay: false };

        let arm_names = [
            "Base_NoMem",
            "Pure_Tier1",
            "Pure_Tier2_ZRK3_DenseL5",
            "Pure_Tier2_ZRK3_SparseLex",
            "TwoTier_NoPreP0",
            "TwoTier_PreP0_Unified",
            "TextRAG_DenseL5",
            "TextRAG_SparseLex",
        ];
        let mut accs: Vec<LbArmAcc> = (0..arm_names.len()).map(|_| LbArmAcc::default()).collect();
        let mut trace_w = BufWriter::new(File::create(&lb_traces_path).unwrap());

        // Sampler temp=0.6 / top_k=40 / top_p=0.95 (ZERO temperature=0!) + decode_256
        let decode_256 = |ink: &mut Inkling, pos0: usize, seed_d: u64| -> (String, Vec<f32>, f64, f64, usize, usize, bool) {
            let t_d = Instant::now();
            let lg0 = ink.eng.logits().to_vec();
            let mut samp = Sampler::new(0.6, 40, 0.95, softcap, seed_d);
            let mut cur = samp.sample(&lg0);
            let f_ms = t_d.elapsed().as_secs_f64() * 1e3;
            let mut bytes = Vec::new();
            let mut pos = pos0;
            let mut n_gen = 0usize;
            let mut stopped = false;
            for _ in 0..LB_MAX_NEW {
                n_gen += 1;
                if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { stopped = true; break; }
                bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
                ink.eng.set_tokens(pos, &[cur]);
                wait_ok(&ink.eng.step(pos, true, false), "m6d_d256");
                pos += 1;
                cur = samp.sample(&ink.eng.logits());
            }
            (String::from_utf8_lossy(&bytes).into_owned(), lg0, f_ms, t_d.elapsed().as_secs_f64() * 1e3, n_gen, pos, !stopped && n_gen >= LB_MAX_NEW)
        };

        // OOD diagnostics collectors on Pure_Tier1 (Arm 1)
        let mut t1_need_y: Vec<bool> = Vec::new();
        let mut t1_need_g1: Vec<f32> = Vec::new();
        let mut t1_need_g2: Vec<f32> = Vec::new();
        let mut t1_need_mg2: Vec<f32> = Vec::new();
        let mut t1_need_z: Vec<f32> = Vec::new();
        let mut t1_need_cos: Vec<f32> = Vec::new();
        let mut t1_mem_fail_y: Vec<bool> = Vec::new();
        let mut t1_mem_r: Vec<f32> = Vec::new();
        let mut t1_mem_ef: Vec<f32> = Vec::new();
        let mut t1_mem_uv: Vec<f32> = Vec::new();
        let mut t1_mem_r1_hits = 0usize;
        let mut t1_mem_r2_hits = 0usize;

        let mut rng = 0x6D01_CAFE_2026_1218u64;
        let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };
        let mut unrel_max_norm_lex = 0.0f32;
        let mut mem_min_norm_lex = f32::INFINITY;
        let mut pre_p0_fallback_log = Vec::new();

        for (ti, task) in tasks.iter().enumerate() {
            let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
            let cue_toks = ink.encode(&task.cue, false);
            let q_toks = ink.encode(&task.question, false);
            let seed = 600000 + (ti as u64) * 31;
            let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };
            let gold_desc = task.accept_groups.iter().map(|g| g.join("/")).collect::<Vec<_>>().join(" && ");

            let base_lg = if task.mode == "unrelated_quietness" {
                ink.switch(s_cached).unwrap();
                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                ink.prefill_stage(&u_toks, false, true).unwrap();
                let mut pos = ink.fed();
                for (ci, &ct) in cue_toks.iter().enumerate() {
                    ink.eng.set_tokens(pos, &[ct]);
                    wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "bc");
                    pos += 1;
                }
                let lg = ink.eng.logits().to_vec();
                ink.switch(home).unwrap();
                Some(lg)
            } else { None };

            // Randomized 8-arm ABAB order per task
            let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
            for idx_sh in (1..8).rev() {
                let j = (next_u64() as usize) % (idx_sh + 1);
                order.swap(idx_sh, j);
            }

            for &ai in &order {
                let out = match ai {
                    // 0: Base_NoMem
                    0 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "b0c");
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: 0.0,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: 0, mnt_ns: None, pre_fast: false, inloop_esc: false, abst: true,
                            trig_logit: false, trig_uv: false, trig_comp: false, lex_us: None,
                            last_g1: 0.0, last_g2: 0.0, max_g1: 0.0, max_g2: 0.0, z_top1: 0.0, max_z: 0.0,
                            cos_sim: 0.0, r_est: 0.0, uv_top1: 0.0, esc_full_logit: 0.0, top1_cid: -1, top2_cid: -1,
                        }
                    }
                    // 1: Pure_Tier1 (warm prefix, LoopSynapse only, ZERO ZRK3)
                    1 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        {
                            let mut lsb = ink.eng.loopsynapse.borrow_mut();
                            let ls = lsb.as_mut().unwrap();
                            ls.restore_salience(lb_sys_sal.0, lb_sys_sal.1, &lb_sys_sal.2);
                            ls.disable_p1 = false;
                            ls.disable_p2 = false;
                            ls.enabled = true;
                        }
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let (lg1, lg2, mut mg1, mut mg2, _, _, mz) = read_prompt_gate_telemetry(&ink, u_toks.len());
                        let (ro_u, cid1, cid2) = {
                            let lsb = ink.eng.loopsynapse.borrow();
                            let ls = lsb.as_ref().unwrap();
                            let ro = ls.read_route_out(u_toks.len() - 1);
                            let c1 = if ro.topk_idx[0] >= 0 { ls.bank_chunk_ids[ro.topk_idx[0] as usize] } else { -1 };
                            let c2 = if ro.topk_idx[1] >= 0 && (ro.topk_idx[1] as usize) < ls.bank_chunk_ids.len() { ls.bank_chunk_ids[ro.topk_idx[1] as usize] } else { -1 };
                            (ro, c1, c2)
                        };
                        let dec = decide_escalation_v52(&ink, u_toks.len() - 1, esc_cfg_v52);
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "t1c");
                            let (cg1, cg2) = ink.eng.loopsynapse.borrow().as_ref().unwrap().read_gates(0);
                            if cg1 > mg1 { mg1 = cg1; }
                            if cg2 > mg2 { mg2 = cg2; }
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: 0.0,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: 0, mnt_ns: None, pre_fast: false, inloop_esc: false,
                            abst: dec.is_quiet_abstain, trig_logit: dec.trig_logit, trig_uv: dec.trig_uv, trig_comp: dec.trig_comp_slots,
                            lex_us: None, last_g1: lg1, last_g2: lg2, max_g1: mg1, max_g2: mg2,
                            z_top1: ro_u.z_top1, max_z: mz, cos_sim: ro_u.cos_sim_top1,
                            r_est: ro_u.r_est, uv_top1: ro_u.uv_top1, esc_full_logit: ro_u.esc_full_logit,
                            top1_cid: cid1, top2_cid: cid2,
                        }
                    }
                    // 2: Pure_Tier2_ZRK3_DenseL5 (warm prefix, dense L5 qcap billed INSIDE t0, identical lb_eff_lex_thr)
                    2 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        let (q_l5_win, qms) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                        let (pages, biases, pis, abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let mut brd = 0u64;
                        let mut mns = None;
                        if !abst && !pages.is_empty() {
                            brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                            mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                        } else {
                            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        }
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "zdc");
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: qms,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: brd, mnt_ns: mns, pre_fast: false, inloop_esc: false, abst,
                            trig_logit: false, trig_uv: false, trig_comp: false, lex_us: None,
                            last_g1: 0.0, last_g2: 0.0, max_g1: 0.0, max_g2: 0.0, z_top1: 0.0, max_z: 0.0,
                            cos_sim: 0.0, r_est: 0.0, uv_top1: 0.0, esc_full_logit: 0.0, top1_cid: -1, top2_cid: -1,
                        }
                    }
                    // 3: Pure_Tier2_ZRK3_SparseLex (warm prefix, ~39us sparse lexical routing, identical lb_eff_lex_thr, ZERO LoopSynapse!)
                    3 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let t_lx = Instant::now();
                        let (pages, biases, pis, abst) = route_doc_prior(&router, &bank, &chunk_pages, &[], &task.question, &q_toks, temporal, sparse_only_cfg, lb_eff_lex_thr);
                        let lx_us = t_lx.elapsed().as_secs_f64() * 1e6;
                        let mut brd = 0u64;
                        let mut mns = None;
                        if !abst && !pages.is_empty() {
                            brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                            mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                        } else {
                            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        }
                        ink.prefill_stage(&u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "zsc");
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: 0.0,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: brd, mnt_ns: mns, pre_fast: false, inloop_esc: false, abst,
                            trig_logit: false, trig_uv: false, trig_comp: false, lex_us: Some(lx_us),
                            last_g1: 0.0, last_g2: 0.0, max_g1: 0.0, max_g2: 0.0, z_top1: 0.0, max_z: 0.0,
                            cos_sim: 0.0, r_est: 0.0, uv_top1: 0.0, esc_full_logit: 0.0, top1_cid: -1, top2_cid: -1,
                        }
                    }
                    // 4: TwoTier_NoPreP0 (warm prefix, LoopSynapse runs FIRST on every query; escalates strictly via val-calibrated tau_uv / tau_full_logit / tau_comp_slots!)
                    4 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        {
                            let mut lsb = ink.eng.loopsynapse.borrow_mut();
                            let ls = lsb.as_mut().unwrap();
                            ls.restore_salience(lb_sys_sal.0, lb_sys_sal.1, &lb_sys_sal.2);
                            ls.disable_p1 = false;
                            ls.disable_p2 = false;
                            ls.enabled = true;
                        }
                        ink.prefill_stage(&u_toks, false, false).unwrap();
                        let (lg1, lg2, mut mg1, mut mg2, _, _, mz) = read_prompt_gate_telemetry(&ink, u_toks.len());
                        let dec = decide_escalation_v52(&ink, u_toks.len() - 1, esc_cfg_v52);
                        let mut inloop_esc = false;
                        let mut abst = dec.is_quiet_abstain;
                        let mut brd = 0u64;
                        let mut mns = None;
                        let mut qms = 0.0f64;
                        if dec.escalate {
                            if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                            let (q_l5_win, q_t) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                            qms = q_t;
                            let (pages, biases, pis, r_abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                            if !r_abst && !pages.is_empty() {
                                inloop_esc = true;
                                brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                                ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                                mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                                ink.prefill_stage(&u_toks, false, true).unwrap();
                            } else {
                                abst = true;
                                ink.release_batch_arena();
                                ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                            }
                        } else {
                            ink.release_batch_arena();
                        }
                        let ls_still_on = ink.eng.loopsynapse.borrow().as_ref().unwrap().enabled;
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "nop0c");
                            if ls_still_on {
                                let (cg1, cg2) = ink.eng.loopsynapse.borrow().as_ref().unwrap().read_gates(0);
                                if cg1 > mg1 { mg1 = cg1; }
                                if cg2 > mg2 { mg2 = cg2; }
                            }
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: qms,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: brd, mnt_ns: mns, pre_fast: false, inloop_esc, abst,
                            trig_logit: dec.trig_logit, trig_uv: dec.trig_uv, trig_comp: dec.trig_comp_slots,
                            lex_us: None, last_g1: lg1, last_g2: lg2, max_g1: mg1, max_g2: mg2,
                            z_top1: 0.0, max_z: mz, cos_sim: 0.0, r_est: dec.r_est, uv_top1: dec.uv_top1,
                            esc_full_logit: dec.esc_full_logit, top1_cid: dec.top1_cid, top2_cid: -1,
                        }
                    }
                    // 5: TwoTier_PreP0_Unified (warm prefix, ~39us Pre-P0 lexical fast-path into ZRK3 when uncaptured_var_slots > tau_comp_slots, else LoopSynapse Tier-1 + val-calibrated escalation!)
                    5 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let (pre_pages, pre_biases, pre_pis, _top_did, _top_lex, norm_lex, pre_us, fast_hit) = pre_p0_lexical_route(
                            &router.sparse, &bank, &chunk_pages, &uv_comp_by_doc, &task.question, &q_toks,
                            temporal, None, tau_lex_pre_p0_norm, tau_comp_slots,
                        );
                        if task.mode == "unrelated_quietness" {
                            if norm_lex > unrel_max_norm_lex { unrel_max_norm_lex = norm_lex; }
                        } else if norm_lex < mem_min_norm_lex {
                            mem_min_norm_lex = norm_lex;
                        }
                        let mut pre_fast = false;
                        let mut inloop_esc = false;
                        let mut abst = false;
                        let mut trig_logit = false;
                        let mut trig_uv = false;
                        let mut trig_comp = false;
                        let mut brd = 0u64;
                        let mut mns = None;
                        let mut qms = 0.0f64;
                        let (mut lg1, mut lg2, mut mg1, mut mg2, mut mz) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                        let (mut r_est, mut uv_top1, mut ef_l, mut cid1) = (0.0f32, 0.0f32, 0.0f32, -1i64);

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
                            {
                                let mut lsb = ink.eng.loopsynapse.borrow_mut();
                                let ls = lsb.as_mut().unwrap();
                                ls.restore_salience(lb_sys_sal.0, lb_sys_sal.1, &lb_sys_sal.2);
                                ls.disable_p1 = false;
                                ls.disable_p2 = false;
                                ls.enabled = true;
                            }
                            ink.prefill_stage(&u_toks, false, false).unwrap();
                            let (a1, a2, b1, b2, _, _, z1) = read_prompt_gate_telemetry(&ink, u_toks.len());
                            lg1 = a1; lg2 = a2; mg1 = b1; mg2 = b2; mz = z1;
                            let dec = decide_escalation_v52(&ink, u_toks.len() - 1, esc_cfg_v52);
                            abst = dec.is_quiet_abstain;
                            trig_logit = dec.trig_logit;
                            trig_uv = dec.trig_uv;
                            trig_comp = dec.trig_comp_slots;
                            r_est = dec.r_est;
                            uv_top1 = dec.uv_top1;
                            ef_l = dec.esc_full_logit;
                            cid1 = dec.top1_cid;
                            if dec.escalate {
                                if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                                let (q_l5_win, q_t) = capture_q_l5_fast(&mut ink, s_qcap, &empty_qcap_cs, s_cached, &task.question);
                                qms = q_t;
                                let (pages, biases, pis, r_abst) = route_doc_prior(&router, &bank, &chunk_pages, &q_l5_win, &task.question, &q_toks, temporal, hyb_cfg, lb_eff_lex_thr);
                                if !r_abst && !pages.is_empty() {
                                    inloop_esc = true;
                                    brd = (pages.len() * ZRK3_PAGE_BYTES) as u64;
                                    ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                                    mns = Some(mount_zrk3_timed(&ink, &bank, &pages, &biases, &pis, SLOT_MASK_ALL));
                                    ink.prefill_stage(&u_toks, false, true).unwrap();
                                } else {
                                    abst = true;
                                    ink.release_batch_arena();
                                    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                                }
                            } else {
                                ink.release_batch_arena();
                            }
                        }
                        let ls_still_on = ink.eng.loopsynapse.borrow().as_ref().unwrap().enabled;
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "p0c");
                            if ls_still_on {
                                let (cg1, cg2) = ink.eng.loopsynapse.borrow().as_ref().unwrap().read_gates(0);
                                if cg1 > mg1 { mg1 = cg1; }
                                if cg2 > mg2 { mg2 = cg2; }
                            }
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: qms,
                            prompt_toks: lb_sys_len + u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: brd, mnt_ns: mns, pre_fast, inloop_esc, abst,
                            trig_logit, trig_uv, trig_comp, lex_us: Some(pre_us),
                            last_g1: lg1, last_g2: lg2, max_g1: mg1, max_g2: mg2,
                            z_top1: 0.0, max_z: mz, cos_sim: 0.0, r_est, uv_top1, esc_full_logit: ef_l,
                            top1_cid: cid1, top2_cid: -1,
                        }
                    }
                    // 6: TextRAG_Baseline (warm prefix, dense L5 qcap billed INSIDE t0, identical lb_eff_lex_thr)
                    6 => {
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
                            for &p in &pages {
                                ctx.push_str(&decode_toks_lossy(&ink.tk, bank.valid_tokens(p)));
                                ctx.push('\n');
                            }
                            let rag_u_str = format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question);
                            ink.encode(&rag_u_str, true)
                        };
                        ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "rc");
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: qms,
                            prompt_toks: lb_sys_len + rag_u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: 0, mnt_ns: None, pre_fast: false, inloop_esc: false, abst,
                            trig_logit: false, trig_uv: false, trig_comp: false, lex_us: None,
                            last_g1: 0.0, last_g2: 0.0, max_g1: 0.0, max_g2: 0.0, z_top1: 0.0, max_z: 0.0,
                            cos_sim: 0.0, r_est: 0.0, uv_top1: 0.0, esc_full_logit: 0.0, top1_cid: -1, top2_cid: -1,
                        }
                    }
                    // 7: TextRAG_SparseLex (warm prefix, ~39us sparse lexical routing, ZERO dense L5 qcap, identical lb_eff_lex_thr!)
                    7 => {
                        ink.switch(s_cached).unwrap();
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                        if let Some(ref mut ls) = *ink.eng.loopsynapse.borrow_mut() { ls.enabled = false; }
                        let t0 = Instant::now();
                        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
                        let t_lx = Instant::now();
                        let (pages, _, _, abst) = route_doc_prior(&router, &bank, &chunk_pages, &[], &task.question, &q_toks, temporal, sparse_only_cfg, lb_eff_lex_thr);
                        let lx_us = t_lx.elapsed().as_secs_f64() * 1e6;
                        let rag_u_toks = if abst || pages.is_empty() {
                            u_toks.clone()
                        } else {
                            let mut ctx = String::from("Reference Notes:\n");
                            for &p in &pages {
                                ctx.push_str(&decode_toks_lossy(&ink.tk, bank.valid_tokens(p)));
                                ctx.push('\n');
                            }
                            let rag_u_str = format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question);
                            ink.encode(&rag_u_str, true)
                        };
                        ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                        let mut pos = ink.fed();
                        for (ci, &ct) in cue_toks.iter().enumerate() {
                            ink.eng.set_tokens(pos, &[ct]);
                            wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "rsc");
                            pos += 1;
                        }
                        let pms = t0.elapsed().as_secs_f64() * 1e3;
                        let (ans, lg0, fms, dms, ng, epos, hc) = decode_256(&mut ink, pos, seed);
                        ink.switch(home).unwrap();
                        ArmRunOut {
                            ans, lg0, ttft_ms: pms + fms, tot_ms: pms + dms, qcap_ms: 0.0,
                            prompt_toks: lb_sys_len + rag_u_toks.len() + cue_toks.len(), gen_toks: ng, end_pos: epos,
                            hit_cap: hc, t2_bytes: 0, mnt_ns: None, pre_fast: false, inloop_esc: false, abst,
                            trig_logit: false, trig_uv: false, trig_comp: false, lex_us: Some(lx_us),
                            last_g1: 0.0, last_g2: 0.0, max_g1: 0.0, max_g2: 0.0, z_top1: 0.0, max_z: 0.0,
                            cos_sim: 0.0, r_est: 0.0, uv_top1: 0.0, esc_full_logit: 0.0, top1_cid: -1, top2_cid: -1,
                        }
                    }
                    _ => unreachable!(),
                };

                // SWA ring wraparound guard (strictly outside t0!)
                let swa_cap = ink.eng.swa_cap.get();
                if out.end_pos + 4 >= swa_cap {
                    ink.drop_session(s_cached).unwrap();
                    let (new_s, new_len, _, _) = build_warm_lb_session(&mut ink, home, &lb_sys_toks);
                    assert_eq!(new_len, lb_sys_len);
                    s_cached = new_s;
                    s_cached_rebuilds += 1;
                }

                let (ok_clean, _acc_ok, hit_forbid) = grade_lb_clean(task, &out.ans);
                let ok_cue_ref = grade_lb_cue_concat(task, &out.ans);
                let kl_opt = if task.mode == "unrelated_quietness" {
                    base_lg.as_ref().map(|b| kl_vocab_softcap(b, &out.lg0, softcap))
                } else { None };

                writeln!(
                    trace_w,
                    "{{\"id\": \"{}\", \"mode\": \"{}\", \"target_chunk_id\": {}, \"arm\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {}, \"hit_cap\": {}, \"preP0_fast\": {}, \"inloop_esc\": {}, \"abstain\": {}, \"trig_logit\": {}, \"trig_uv\": {}, \"trig_comp\": {}, \"ttft_ms\": {:.2}, \"qcap_l5_ms\": {:.2}, \"last_g_p1\": {:.6}, \"last_g_p2\": {:.6}, \"max_prompt_g_p1\": {:.6}, \"max_prompt_g_p2\": {:.6}, \"max_prompt_z_top1\": {:.4}, \"r_est\": {:.6}, \"uv_top1\": {:.4}, \"esc_full_logit\": {:.4}, \"top1_cid\": {}, \"kl_div\": {}, \"hit_forbid\": {hit_forbid}, \"pred\": \"{}\", \"cue\": \"{}\", \"gold\": \"{}\", \"pass\": {ok_clean}, \"pass_cue_concat_ref\": {ok_cue_ref}}}",
                    task.tid, task.mode, task.target_chunk_id, arm_names[ai], out.prompt_toks, out.gen_toks, out.hit_cap,
                    out.pre_fast, out.inloop_esc, out.abst, out.trig_logit, out.trig_uv, out.trig_comp,
                    out.ttft_ms, out.qcap_ms, out.last_g1, out.last_g2, out.max_g1, out.max_g2, out.max_z,
                    out.r_est, out.uv_top1, out.esc_full_logit, out.top1_cid,
                    match kl_opt { Some(k) => format!("{k:.6}"), None => "null".to_string() },
                    json_esc(&out.ans), json_esc(&task.cue), json_esc(&gold_desc)
                ).unwrap();

                if ai == 1 {
                    let is_mem = task.mode != "unrelated_quietness";
                    t1_need_y.push(is_mem);
                    t1_need_g1.push(out.last_g1);
                    t1_need_g2.push(out.last_g2);
                    t1_need_mg2.push(out.max_g2);
                    t1_need_z.push(out.z_top1);
                    t1_need_cos.push(out.cos_sim);
                    if is_mem {
                        t1_mem_fail_y.push(!ok_clean);
                        t1_mem_r.push(out.r_est);
                        t1_mem_ef.push(out.esc_full_logit);
                        t1_mem_uv.push(out.uv_top1);
                        if out.top1_cid == task.target_chunk_id as i64 { t1_mem_r1_hits += 1; }
                        if out.top1_cid == task.target_chunk_id as i64 || out.top2_cid == task.target_chunk_id as i64 { t1_mem_r2_hits += 1; }
                    }
                }

                let a = &mut accs[ai];
                if out.hit_cap { a.hit_cap_count += 1; if !ok_clean { a.hit_cap_fail_count += 1; } }
                if let Some(lus) = out.lex_us { a.lex_us.push(lus); }
                a.pass_all80.push(ok_clean);
                a.qcap_ms.push(out.qcap_ms);
                if task.mode == "unrelated_quietness" {
                    if ok_clean { a.unrel_h += 1; }
                    if ok_cue_ref { a.unrel_h_cue_ref += 1; }
                    if out.pre_fast { a.unrel_pre_p0_false += 1; }
                    if out.inloop_esc { a.unrel_inloop_esc += 1; }
                    if out.abst { a.unrel_abst += 1; }
                    if let Some(k) = kl_opt { a.unrel_kl.push(k); }
                    a.unrel_last_g1.push(out.last_g1 as f64);
                    a.unrel_last_g2.push(out.last_g2 as f64);
                    a.unrel_max_g1.push(out.max_g1 as f64);
                    a.unrel_max_g2.push(out.max_g2 as f64);
                    a.ttft_unrel.push(out.ttft_ms);
                    a.qcap_ms_unrel.push(out.qcap_ms);
                } else {
                    a.pass_mem60.push(ok_clean);
                    if ok_clean { a.mem_h += 1; }
                    else { a.misses.push(format!("{}:{}(fast={},inloop={},hc={})", task.tid, task.mode, out.pre_fast, out.inloop_esc, out.hit_cap)); }
                    if ok_cue_ref { a.mem_h_cue_ref += 1; }
                    if out.pre_fast { a.mem_pre_p0_fast += 1; *a.by_mode_fast.entry(task.mode.clone()).or_insert(0) += 1; }
                    else if out.inloop_esc {
                        a.mem_inloop_esc += 1;
                        if out.trig_logit { a.mem_esc_by_logit += 1; }
                        if out.trig_uv { a.mem_esc_by_uv += 1; }
                        if out.trig_comp { a.mem_esc_by_comp += 1; }
                    } else if out.abst { a.mem_abst += 1; }
                    else if matches!(ai, 1 | 4 | 5) { a.mem_t1_stay += 1; }
                    a.ttft_mem.push(out.ttft_ms);
                    a.qcap_ms_mem.push(out.qcap_ms);
                }
                let e = a.by_mode_h.entry(task.mode.clone()).or_insert((0, 0));
                if ok_clean { e.0 += 1; }
                e.1 += 1;
                a.t2_bytes += out.t2_bytes;
                a.ttft.push(out.ttft_ms);
                a.tot.push(out.tot_ms);
                if let Some(x) = out.mnt_ns { a.mnt.push(x); }
            }
        }
        trace_w.flush().unwrap();

        // Post-loop warm prefix integrity check (0.0e0!)
        let lb_sys_parity_end = verify_warm_lb_parity(&mut ink, home, s_cached, &lb_sys_toks, lb_sys_len, &lb_sys_cs, &tasks[0].question);
        eprintln!("[Stage 0 LB warm prefix parity END] max_abs_diff={lb_sys_parity_end:.1e} (s_cached_rebuilds={s_cached_rebuilds})");
        assert_eq!(lb_sys_parity_end, 0.0, "Warm s_cached prefix parity END FAILED!");

        // 10-query cold-vs-warm prefix subsidy reference (5 mem + 5 unrel)
        let (cold_ref_warm_ms, cold_ref_cold_ms, cold_ref_delta_ms) = {
            let mut ref_idxs: Vec<usize> = (0..tasks.len()).filter(|&idx| tasks[idx].mode != "unrelated_quietness").take(5).collect();
            ref_idxs.extend((0..tasks.len()).filter(|&idx| tasks[idx].mode == "unrelated_quietness").take(5));
            let mut w_ms = Vec::new();
            let mut c_ms = Vec::new();
            for &ti in &ref_idxs {
                let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", tasks[ti].question), true);
                let mut q_pref_toks = lb_sys_toks.clone();
                q_pref_toks.extend_from_slice(&u_toks);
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
            let wm = mean(&w_ms);
            let cm = mean(&c_ms);
            eprintln!("  [10-Query Prefix Cache Reference] warm={wm:.2}ms vs cold={cm:.2}ms -> CachedSysPrefix subsidy={:+.2}ms", wm - cm);
            (wm, cm, cm - wm)
        };
        ink.drop_session(s_cached).unwrap();

        eprintln!("\n=== SUITE B: LivingBench-Phlo 100% SYMMETRIC 7-ARM ABAB (tag={tag}, decode_{LB_MAX_NEW}, Sampler 0.6/40/0.95, {:.1}s) ===", t_b.elapsed().as_secs_f64());
        eprintln!("  [Val-Calibrated Symmetry] eff_lex_thr_lb={lb_eff_lex_thr:.2} (ALL arms!) | unrel_max_norm_lex={unrel_max_norm_lex:.4} vs tau={tau_lex_pre_p0_norm:.4} | mem_min_norm_lex={mem_min_norm_lex:.4} | PreP0 fallbacks={:?}", pre_p0_fallback_log);

        let pure_zrk_b = accs[2].t2_bytes.max(1) as f64;
        let mut rows = Vec::new();
        for (idx_a, name) in arm_names.iter().enumerate() {
            let a = &accs[idx_a];
            let all_h = a.mem_h + a.unrel_h;
            let all_h_cue = a.mem_h_cue_ref + a.unrel_h_cue_ref;
            let bw_sv = 100.0 * (1.0 - a.t2_bytes as f64 / pure_zrk_b);
            let (ci_lo, ci_hi) = bootstrap_mean_ci(&a.ttft, 3001 + idx_a as u64);
            let (wm_lo, wm_hi) = wilson_ci_95(a.mem_h, 60);
            let (wa_lo, wa_hi) = wilson_ci_95(all_h, 80);
            let hc_rate = a.hit_cap_count as f64 / 80.0;
            let tt_mean = mean(&a.ttft);
            let qc_mean = mean(&a.qcap_ms);
            eprintln!(
                "  {:<26} | mem60={:2}/60 ({:.4} [{:.3},{:.3}]) unrel={:2}/20 all80={:2}/80 ({:.4}) | preP0={:2} inloop={:2} t1_stay={:2} mem_abst={:2} u_abst={:2}/20 | KL={:.6} u_max_g2={:.4} | hc={:2}/80(fail={}) | TTFT={:5.1}ms [{:5.1},{:5.1}] (qcap={:5.1}, excl={:5.1}) mem={:5.1} unrel={:5.1}",
                name, a.mem_h, a.mem_h as f64 / 60.0, wm_lo, wm_hi, a.unrel_h, all_h, all_h as f64 / 80.0,
                a.mem_pre_p0_fast, a.mem_inloop_esc, a.mem_t1_stay, a.mem_abst, a.unrel_abst,
                mean(&a.unrel_kl), pct(&a.unrel_max_g2, 1.0), a.hit_cap_count, a.hit_cap_fail_count,
                tt_mean, ci_lo, ci_hi, qc_mean, tt_mean - qc_mean, mean(&a.ttft_mem), mean(&a.ttft_unrel)
            );
            if !a.misses.is_empty() && a.misses.len() <= 15 {
                eprintln!("    misses: {:?}", a.misses);
            }
            let mut mjs = Vec::new();
            for md in ["multi_doc_qa", "bitemporal_current", "bitemporal_audit", "situation_recall", "unrelated_quietness"] {
                let (h, n) = a.by_mode_h.get(md).copied().unwrap_or((0, 0));
                let pf = a.by_mode_fast.get(md).copied().unwrap_or(0);
                mjs.push(format!("\"{md}\": {{\"hits\": {h}, \"n\": {n}, \"acc\": {:.4}, \"preP0_fast\": {pf}}}", h as f64 / n.max(1) as f64));
            }
            rows.push(format!(
                "    \"{name}\": {{\"memory_60_hits\": {}, \"memory_60_acc\": {:.4}, \"memory_60_wilson95\": [{wm_lo:.4}, {wm_hi:.4}], \"unrelated_20_hits\": {}, \"all_80_hits\": {all_h}, \"all_80_acc\": {:.4}, \"all_80_wilson95\": [{wa_lo:.4}, {wa_hi:.4}], \"cue_concat_ref_mem60_hits\": {}, \"cue_concat_ref_all80_hits\": {all_h_cue}, \"preP0_zero_second_pass_hits\": {}, \"inloop_esc_count\": {}, \"t1_stay_count\": {}, \"mem_abstain_count\": {}, \"esc_by_logit_count\": {}, \"esc_by_uv_count\": {}, \"esc_by_comp_slots_count\": {}, \"unrelated_false_preP0_count\": {}, \"unrelated_inloop_esc_count\": {}, \"unrelated_abstain_count\": {}, \"hit_cap_count\": {}, \"hit_cap_fail_count\": {}, \"hit_cap_rate\": {:.4}, \"unrelated_mean_kl\": {:.6}, \"unrelated_max_kl\": {:.6}, \"unrel_mean_last_g_p1\": {:.6}, \"unrel_mean_last_g_p2\": {:.6}, \"unrel_max_last_g_p2\": {:.6}, \"unrel_mean_max_prompt_g_p1\": {:.6}, \"unrel_max_max_prompt_g_p1\": {:.6}, \"unrel_mean_max_prompt_g_p2\": {:.6}, \"unrel_p95_max_prompt_g_p2\": {:.6}, \"unrel_max_max_prompt_g_p2\": {:.6}, \"tier2_kv_bytes_read\": {}, \"tier2_kv_mib_read\": {:.2}, \"tier2_bw_saved_vs_pure_zrk3_pct\": {bw_sv:.2}, \"ttft_mean_ms\": {tt_mean:.2}, \"ttft_ci95_ms\": [{ci_lo:.2}, {ci_hi:.2}], \"ttft_median_ms\": {:.2}, \"ttft_p95_ms\": {:.2}, \"ttft_mem60_mean_ms\": {:.2}, \"ttft_unrel20_mean_ms\": {:.2}, \"qcap_l5_mean_ms\": {qc_mean:.2}, \"qcap_l5_mem60_mean_ms\": {:.2}, \"qcap_l5_unrel20_mean_ms\": {:.2}, \"ttft_excl_qcap_mean_ms\": {:.2}, \"tot_mean_ms\": {:.2}, \"zrk3_mount_mean_ns\": {:.1}, \"sparse_lex_mean_us\": {:.1}, \"misses\": [{}], \"by_mode\": {{{}}}}}",
                a.mem_h, a.mem_h as f64 / 60.0, a.unrel_h, all_h as f64 / 80.0, a.mem_h_cue_ref,
                a.mem_pre_p0_fast, a.mem_inloop_esc, a.mem_t1_stay, a.mem_abst,
                a.mem_esc_by_logit, a.mem_esc_by_uv, a.mem_esc_by_comp,
                a.unrel_pre_p0_false, a.unrel_inloop_esc, a.unrel_abst,
                a.hit_cap_count, a.hit_cap_fail_count, hc_rate,
                mean(&a.unrel_kl), a.unrel_kl.iter().copied().fold(0.0f64, f64::max),
                mean(&a.unrel_last_g1), mean(&a.unrel_last_g2), pct(&a.unrel_last_g2, 1.0),
                mean(&a.unrel_max_g1), pct(&a.unrel_max_g1, 1.0),
                mean(&a.unrel_max_g2), pct(&a.unrel_max_g2, 0.95), pct(&a.unrel_max_g2, 1.0),
                a.t2_bytes, a.t2_bytes as f64 / (1024.0 * 1024.0),
                pct(&a.ttft, 0.50), pct(&a.ttft, 0.95), mean(&a.ttft_mem), mean(&a.ttft_unrel),
                mean(&a.qcap_ms_mem), mean(&a.qcap_ms_unrel), tt_mean - qc_mean,
                mean(&a.tot), mean(&a.mnt), mean(&a.lex_us),
                a.misses.iter().map(|s| format!("\"{}\"", json_esc(s))).collect::<Vec<_>>().join(", "),
                mjs.join(", ")
            ));
        }

        // Paired TTFT deltas & exact McNemar p-values
        // 0:Base, 1:Pure_Tier1, 2:Pure_Tier2_DenseL5, 3:Pure_Tier2_SparseLex, 4:TwoTier_NoPreP0, 5:TwoTier_PreP0_Unified, 6:TextRAG
        let diff_vec = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b.iter()).map(|(x, y)| x - y).collect() };
        let pd = |i1: usize, i2: usize, seed_d: u64| -> (f64, f64, f64) {
            let dv = diff_vec(&accs[i1].ttft, &accs[i2].ttft);
            let (lo, hi) = bootstrap_mean_ci(&dv, seed_d);
            (mean(&dv), lo, hi)
        };
        let (d_p0_dl5, d_p0_dl5_lo, d_p0_dl5_hi) = pd(5, 2, 7771);
        let (d_p0_spx, d_p0_spx_lo, d_p0_spx_hi) = pd(5, 3, 7772);
        let (d_p0_np0, d_p0_np0_lo, d_p0_np0_hi) = pd(5, 4, 7773);
        let (d_p0_rag, d_p0_rag_lo, d_p0_rag_hi) = pd(5, 6, 7774);
        let (d_p0_bas, d_p0_bas_lo, d_p0_bas_hi) = pd(5, 0, 7775);
        let (d_spx_dl5, d_spx_dl5_lo, d_spx_dl5_hi) = pd(3, 2, 7776);
        let (d_spx_rag, d_spx_rag_lo, d_spx_rag_hi) = pd(3, 6, 7777);
        let (d_np0_dl5, d_np0_dl5_lo, d_np0_dl5_hi) = pd(4, 2, 7778);
        let (d_spx_srag, d_spx_srag_lo, d_spx_srag_hi) = pd(3, 7, 7779);
        let (d_p0_srag, d_p0_srag_lo, d_p0_srag_hi) = pd(5, 7, 7780);
        let (d_dl5_drag, d_dl5_drag_lo, d_dl5_drag_hi) = pd(2, 6, 7781);

        let (mc_t1_b_10, mc_t1_b_01, mc_t1_b_p) = mcnemar_exact_p(&accs[1].pass_mem60, &accs[0].pass_mem60);
        let (mc_p0_b_10, mc_p0_b_01, mc_p0_b_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[0].pass_mem60);
        let (mc_p0_dl5_10, mc_p0_dl5_01, mc_p0_dl5_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[2].pass_mem60);
        let (mc_p0_spx_10, mc_p0_spx_01, mc_p0_spx_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[3].pass_mem60);
        let (mc_p0_np0_10, mc_p0_np0_01, mc_p0_np0_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[4].pass_mem60);
        let (mc_p0_rag_10, mc_p0_rag_01, mc_p0_rag_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[6].pass_mem60);
        let (mc_np0_dl5_10, mc_np0_dl5_01, mc_np0_dl5_p) = mcnemar_exact_p(&accs[4].pass_mem60, &accs[2].pass_mem60);
        let (mc_spx_srag_10, mc_spx_srag_01, mc_spx_srag_p) = mcnemar_exact_p(&accs[3].pass_mem60, &accs[7].pass_mem60);
        let (mc_p0_srag_10, mc_p0_srag_01, mc_p0_srag_p) = mcnemar_exact_p(&accs[5].pass_mem60, &accs[7].pass_mem60);

        let ood_au_g1 = compute_auroc(&t1_need_y, &t1_need_g1);
        let ood_au_g2 = compute_auroc(&t1_need_y, &t1_need_g2);
        let ood_au_mg2 = compute_auroc(&t1_need_y, &t1_need_mg2);
        let ood_au_z = compute_auroc(&t1_need_y, &t1_need_z);
        let ood_au_cos = compute_auroc(&t1_need_y, &t1_need_cos);
        let solv_au_r = compute_auroc(&t1_mem_fail_y, &t1_mem_r);
        let solv_au_ef = compute_auroc(&t1_mem_fail_y, &t1_mem_ef);
        let solv_au_uv = compute_auroc(&t1_mem_fail_y, &t1_mem_uv);

        eprintln!(
            "  [Paired TTFT Deltas] PreP0-DenseL5={d_p0_dl5:+.2}ms [{d_p0_dl5_lo:+.2},{d_p0_dl5_hi:+.2}] | PreP0-SparseLex={d_p0_spx:+.2}ms [{d_p0_spx_lo:+.2},{d_p0_spx_hi:+.2}] | PreP0-NoPreP0={d_p0_np0:+.2}ms [{d_p0_np0_lo:+.2},{d_p0_np0_hi:+.2}] | PreP0-TextRAG={d_p0_rag:+.2}ms [{d_p0_rag_lo:+.2},{d_p0_rag_hi:+.2}] ({:.3}x) | SparseLex-DenseL5={d_spx_dl5:+.2}ms | NoPreP0-DenseL5={d_np0_dl5:+.2}ms",
            mean(&accs[6].ttft) / mean(&accs[5].ttft).max(1e-6)
        );
        eprintln!(
            "  [McNemar MEM60] PureT1 vs Base: ({mc_t1_b_10},{mc_t1_b_01}) p={mc_t1_b_p:.4} | PreP0 vs DenseL5: ({mc_p0_dl5_10},{mc_p0_dl5_01}) p={mc_p0_dl5_p:.4} | PreP0 vs SparseLex: ({mc_p0_spx_10},{mc_p0_spx_01}) p={mc_p0_spx_p:.4} | PreP0 vs NoPreP0: ({mc_p0_np0_10},{mc_p0_np0_01}) p={mc_p0_np0_p:.4} | NoPreP0 vs DenseL5: ({mc_np0_dl5_10},{mc_np0_dl5_01}) p={mc_np0_dl5_p:.4}"
        );
        eprintln!(
            "  [Pure_Tier1 OOD Audit] R@1={t1_mem_r1_hits}/60 R@2={t1_mem_r2_hits}/60 | Need AUROC(g_p1={ood_au_g1:.4}, g_p2={ood_au_g2:.4}, max_g_p2={ood_au_mg2:.4}, z={ood_au_z:.4}, cos={ood_au_cos:.4}) | Solvability fail AUROC(r_est={solv_au_r:.4}, logit={solv_au_ef:.4}, uv={solv_au_uv:.4})"
        );

        let j = format!(
            "{{\n  \"tag\": \"{tag}\",\n  \"elapsed_s\": {:.1},\n  \"max_new_tokens\": {LB_MAX_NEW},\n  \"sampler\": {{\"temperature\": 0.6, \"top_k\": 40, \"top_p\": 0.95}},\n  \"symmetry_guarantees\": {{\"warm_cached_sys_prefix_all_arms\": true, \"capture_q_l5_billed_inside_t0\": true, \"identical_val_calibrated_abstention_all_arms\": true, \"hardcoded_thresholds_count\": 0, \"s_cached_rebuilds\": {s_cached_rebuilds}, \"lb_sys_parity_diff_start\": {lb_sys_parity_start:.6e}, \"lb_sys_parity_diff_end\": {lb_sys_parity_end:.6e}}},\n  \"cold_vs_warm_prefix_ref_10q\": {{\"warm_mean_ms\": {cold_ref_warm_ms:.2}, \"cold_mean_ms\": {cold_ref_cold_ms:.2}, \"prefix_cache_savings_ms\": {cold_ref_delta_ms:.2}}},\n  \"traces_path\": \"{}\",\n  \"idf_max_lb\": {idf_max_lb:.4},\n  \"eff_lex_thr_lb_all_arms\": {lb_eff_lex_thr:.2},\n  \"unrel_max_norm_lex\": {unrel_max_norm_lex:.4},\n  \"mem_min_norm_lex\": {mem_min_norm_lex:.4},\n  \"preP0_fallbacks\": [{}],\n  \"pure_tier1_ood_audit\": {{\"r1_hits\": {t1_mem_r1_hits}, \"r2_hits\": {t1_mem_r2_hits}, \"memory_need_auroc\": {{\"g_p1\": {ood_au_g1:.4}, \"g_p2\": {ood_au_g2:.4}, \"max_prompt_g_p2\": {ood_au_mg2:.4}, \"z_top1\": {ood_au_z:.4}, \"cos_sim_top1\": {ood_au_cos:.4}}}, \"solvability_fail_auroc\": {{\"r_est\": {solv_au_r:.4}, \"esc_full_logit\": {solv_au_ef:.4}, \"uv_top1\": {solv_au_uv:.4}}}}},\n  \"mcnemar_mem60\": {{\n    \"pure_tier1_vs_base\": {{\"n10\": {mc_t1_b_10}, \"n01\": {mc_t1_b_01}, \"p_exact\": {mc_t1_b_p:.6}}},\n    \"preP0_vs_base\": {{\"n10\": {mc_p0_b_10}, \"n01\": {mc_p0_b_01}, \"p_exact\": {mc_p0_b_p:.6}}},\n    \"preP0_vs_dense_l5\": {{\"n10\": {mc_p0_dl5_10}, \"n01\": {mc_p0_dl5_01}, \"p_exact\": {mc_p0_dl5_p:.6}}},\n    \"preP0_vs_sparse_lex\": {{\"n10\": {mc_p0_spx_10}, \"n01\": {mc_p0_spx_01}, \"p_exact\": {mc_p0_spx_p:.6}}},\n    \"preP0_vs_no_preP0\": {{\"n10\": {mc_p0_np0_10}, \"n01\": {mc_p0_np0_01}, \"p_exact\": {mc_p0_np0_p:.6}}},\n    \"preP0_vs_textrag\": {{\"n10\": {mc_p0_rag_10}, \"n01\": {mc_p0_rag_01}, \"p_exact\": {mc_p0_rag_p:.6}}},\n    \"no_preP0_vs_dense_l5\": {{\"n10\": {mc_np0_dl5_10}, \"n01\": {mc_np0_dl5_01}, \"p_exact\": {mc_np0_dl5_p:.6}}},\n    \"sparse_lex_zrk3_vs_sparse_lex_rag\": {{\"n10\": {mc_spx_srag_10}, \"n01\": {mc_spx_srag_01}, \"p_exact\": {mc_spx_srag_p:.6}}},\n    \"preP0_vs_sparse_lex_rag\": {{\"n10\": {mc_p0_srag_10}, \"n01\": {mc_p0_srag_01}, \"p_exact\": {mc_p0_srag_p:.6}}}\n  }},\n  \"paired_ttft_deltas_ms\": {{\n    \"preP0_minus_dense_l5\": {{\"mean\": {d_p0_dl5:.2}, \"ci95\": [{d_p0_dl5_lo:.2}, {d_p0_dl5_hi:.2}]}},\n    \"preP0_minus_sparse_lex\": {{\"mean\": {d_p0_spx:.2}, \"ci95\": [{d_p0_spx_lo:.2}, {d_p0_spx_hi:.2}]}},\n    \"preP0_minus_no_preP0\": {{\"mean\": {d_p0_np0:.2}, \"ci95\": [{d_p0_np0_lo:.2}, {d_p0_np0_hi:.2}]}},\n    \"preP0_minus_textrag\": {{\"mean\": {d_p0_rag:.2}, \"ci95\": [{d_p0_rag_lo:.2}, {d_p0_rag_hi:.2}]}},\n    \"preP0_minus_base\": {{\"mean\": {d_p0_bas:.2}, \"ci95\": [{d_p0_bas_lo:.2}, {d_p0_bas_hi:.2}]}},\n    \"sparse_lex_minus_dense_l5\": {{\"mean\": {d_spx_dl5:.2}, \"ci95\": [{d_spx_dl5_lo:.2}, {d_spx_dl5_hi:.2}]}},\n    \"sparse_lex_minus_textrag\": {{\"mean\": {d_spx_rag:.2}, \"ci95\": [{d_spx_rag_lo:.2}, {d_spx_rag_hi:.2}]}},\n    \"no_preP0_minus_dense_l5\": {{\"mean\": {d_np0_dl5:.2}, \"ci95\": [{d_np0_dl5_lo:.2}, {d_np0_dl5_hi:.2}]}},\n    \"sparse_lex_zrk3_minus_sparse_lex_rag\": {{\"mean\": {d_spx_srag:.2}, \"ci95\": [{d_spx_srag_lo:.2}, {d_spx_srag_hi:.2}]}},\n    \"preP0_minus_sparse_lex_rag\": {{\"mean\": {d_p0_srag:.2}, \"ci95\": [{d_p0_srag_lo:.2}, {d_p0_srag_hi:.2}]}},\n    \"dense_l5_zrk3_minus_dense_l5_rag\": {{\"mean\": {d_dl5_drag:.2}, \"ci95\": [{d_dl5_drag_lo:.2}, {d_dl5_drag_hi:.2}]}},\n    \"preP0_speedup_vs_textrag_dense_x\": {:.3},\n    \"sparse_lex_speedup_vs_textrag_dense_x\": {:.3},\n    \"sparse_lex_zrk3_speedup_vs_sparse_lex_rag_x\": {:.3},\n    \"preP0_speedup_vs_sparse_lex_rag_x\": {:.3},\n    \"dense_l5_zrk3_speedup_vs_dense_l5_rag_x\": {:.3}\n  }},\n  \"arms\": {{\n{}\n  }}\n}}",
            t_b.elapsed().as_secs_f64(),
            lb_traces_path.display(),
            pre_p0_fallback_log.iter().map(|s| format!("\"{}\"", json_esc(s))).collect::<Vec<_>>().join(", "),
            mean(&accs[6].ttft) / mean(&accs[5].ttft).max(1e-6),
            mean(&accs[6].ttft) / mean(&accs[3].ttft).max(1e-6),
            mean(&accs[7].ttft) / mean(&accs[3].ttft).max(1e-6),
            mean(&accs[7].ttft) / mean(&accs[5].ttft).max(1e-6),
            mean(&accs[6].ttft) / mean(&accs[2].ttft).max(1e-6),
            rows.join(",\n")
        );
        fs::write(out_dir.join(format!("m6f_{tag}_livingbench_8arm_q4km_receipt.json")), &j).unwrap();
        Some(j)
    } else {
        None
    };

    ink.drop_session(s_qcap).unwrap();

    let combined = format!(
        "{{\n  \"benchmark\": \"H_M6d_LoopSynapse_Symmetric_Unified_Q4KM\",\n  \"tag\": \"{tag}\",\n  \"model\": \"{model_path}\",\n  \"ckpt\": \"{}\",\n  \"num_slots\": {},\n  \"num_gist_slots\": {},\n  \"num_sharp_slots\": {},\n  \"has_shared_esc_w\": {},\n  \"cost_usd\": 0.0,\n  \"elapsed_s\": {:.1},\n  \"hardcoded_thresholds_count\": 0,\n  \"adversarial_grader_selftest\": {{\"n\": {}, \"empty_pass\": {st_empty}, \"empty_groups\": {st_empty_grp}, \"idk_pass\": {st_idk}, \"cue_only_pass\": {st_cue_pass}, \"raw_cue_overlaps_eliminated\": {st_cue_raw_ov}}},\n  \"stage0_1_val_cal\": {{\n    \"disabled_diff\": {dis_diff:.6e},\n    \"rewind_diff\": {rewind_diff:.6e},\n    \"rewind_us\": {rewind_us:.1},\n    \"qcap_reuse_diff\": {qcap_reuse_diff:.6e},\n    \"val_max_comp_slots\": {val_max_comp_slots:.4},\n    \"tau_comp_slots\": {tau_comp_slots:.4},\n    \"val_max_uv_slots\": {val_max_uv_slots:.6},\n    \"tau_uv\": {tau_uv:.6},\n    \"tau_r\": {tau_r:.6},\n    \"tau_full_logit\": {tau_full_logit:.6},\n    \"val_quiet_max_g_p2\": {val_quiet_max_g2:.6},\n    \"val_quiet_max_prompt_g_p2\": {val_quiet_max_prompt_g2:.6},\n    \"val_content_min_g_p2\": {val_content_min_g2:.6},\n    \"tau_quiet\": {tau_quiet:.6},\n    \"tau_quiet_method\": \"{tau_quiet_method}\",\n    \"val_quiet_max_norm_lex\": {val_quiet_max_norm_lex:.4},\n    \"tau_lex_pre_p0_norm\": {tau_lex_pre_p0_norm:.4},\n    \"idf_max_val\": {idf_max_val:.4}\n  }},\n  \"suite_a_hm5b\": {},\n  \"suite_b_livingbench\": {}\n}}\n",
        ckpt.display(),
        weights.cfg.num_slots,
        weights.cfg.num_gist_slots,
        weights.cfg.num_sharp_slots,
        weights.shared_esc_w.is_some(),
        t_global.elapsed().as_secs_f64(),
        lb_tasks.len(),
        suite_a_json.unwrap_or_else(|| "null".to_string()),
        suite_b_json.unwrap_or_else(|| "null".to_string()),
    );
    let comb_path = out_dir.join(format!("m6f_{tag}_symmetric_8arm_q4km_receipt.json"));
    fs::write(&comb_path, combined).unwrap();
    eprintln!("\n[H-M6d SYMMETRIC UNIFIED BENCH COMPLETE | tag={tag}] Saved {} ({:.1}s)", comb_path.display(), t_global.elapsed().as_secs_f64());
}
