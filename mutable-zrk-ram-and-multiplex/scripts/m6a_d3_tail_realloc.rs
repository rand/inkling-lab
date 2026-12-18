//! H-M6a Deliverable 3: Long-Context Mechanistic Hill-Climb of `SinkRealloc` & Generalized `TailRealloc`
//! across `pos in {512, 2048, 4096, 8192}` (`N=32` episodes per length on live `Inkling-2-Mini-Q4_K_M`, `$0` local).
//!
//! Measures directly in Metal 4:
//!   1. Exact 4-region live attention telemetry across all 8 Global-NoPE layers:
//!      `p_vsink(pos)` (built-in learned zero-V sink), `p_bos0(pos)` (token 0 BOS mass),
//!      `p_tail_live(pos)` (`1 <= pos_k <= pos - 1024` distant tail mass),
//!      `p_recent_live(pos)` (`max(1, pos - 1023) <= pos_k <= pos` recent `< 1024` window mass).
//!   2. Head-to-head comparison of 5 memory mergers across `pos in {512, 2048, 4096, 8192}`:
//!      - `Base_NoMem`: no external memory (exact `0.0e0` masked parity verified at pos=2048!)
//!      - `BayesLogPi`: H-M5a winner (`COMBINE_MODE_LSE`, `b_a = 2.5 + log pi_a`)
//!      - `SinkRealloc_VSink`: Carbon virtual-sink-only (`COMBINE_MODE_SINK_REALLOC`, `tau_0 = 0.0`, `b_a = log pi_a`)
//!      - `SinkRealloc_VSinkBos0`: SinkRealloc borrowing from `p_vsink + p_bos0` (`COMBINE_MODE_SINK_BOS_REALLOC`)
//!      - `TailRealloc`: Generalized TailRealloc (`COMBINE_MODE_TAIL_REALLOC`, `alpha = 1.0`, `tau_0 = 0.0`,
//!        borrowing strictly from `p_vsink + p_bos0 + alpha * p_tail_live` while leaving recent `< 1024` weights 100% intact!)
//!   3. Evaluates BOTH:
//!      - Task A: External Memory Recall (`K=4` mounted ZRK3 pages: 1 gold + 3 colliding deployment-ledger distractors
//!        with `HybridRouterV2` Bayesian priors `pi_a`)
//!      - Task B: Non-Memory Live-Window Preservation (fresh canary code at `d ~ 128 < 1024` inside recent live window
//!        while the same `K=4` irrelevant external ZRK3 pages stay mounted -> exact `KL(Base || Merger)` + live accuracy!)
//!   4. Saves full `results/d3_tail_realloc_traces.jsonl`, Wilson 95% CIs, exact paired McNemar p-values, and `hit_cap_rate`.

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::{
    COMBINE_MODE_LSE, COMBINE_MODE_SINK_BOS_REALLOC, COMBINE_MODE_SINK_REALLOC,
    COMBINE_MODE_TAIL_REALLOC,
};
use inkling::metal::wait_ok;
use inkling::router_v2::HybridRouterV2;
use inkling::zrk3::{LiveZrk3Bank, SLOT_MASK_ALL, ZRK3_PAGE_BYTES};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

const POS_GRID: [usize; 4] = [512, 2048, 4096, 8192];
const N_EPS_PER_POS: usize = 32;
const K_MOUNT_DOCS: usize = 4; // 1 gold + 3 colliding ledger distractors!
const B0_BAYES: f32 = 2.5;
const TAU_R_DOC: f32 = 0.50;
const TOKEN_EOS_M5B: u32 = 200_006;

#[derive(Clone)]
struct M5bChunk { chunk_id: i64, t_valid: i64, text: String }
#[derive(Clone)]
struct M5bEpisode { ep_id: String, prompt: String, answer: String, gold_chunk_id: i64, bank_chunk_ids: Vec<i64> }

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String { o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default() }
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 { o.get(k).map(|v| v.as_f64().round() as i64).unwrap_or(0) }
fn j_opt_i64(o: &HashMap<String, JsonVal>, k: &str) -> Option<i64> { match o.get(k) { Some(JsonVal::Num(x)) => Some(x.round() as i64), _ => None } }
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool { match o.get(k) { Some(JsonVal::Bool(b)) => *b, Some(JsonVal::Num(x)) => *x != 0.0, _ => false } }
fn j_i64_vec(o: &HashMap<String, JsonVal>, k: &str) -> Vec<i64> { o[k].as_arr().iter().map(|v| v.as_f64().round() as i64).collect() }

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len()); let mut ch = s.chars();
    while let Some(c) = ch.next() {
        if c == '\\' { match ch.next() { Some('n') => out.push('\n'), Some('t') => out.push('\t'), Some('\\') => out.push('\\'), Some(o) => { out.push('\\'); out.push(o); } None => out.push('\\') } }
        else { out.push(c); }
    }
    out
}

fn load_prose_chunks(path: &PathBuf) -> Vec<String> {
    BufReader::new(File::open(path).unwrap()).lines().map(|x| x.unwrap()).filter(|l| !l.trim().is_empty()).map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        format!("[Archive Memo {}]\n{}\n\n", c[1], unescape(c[7]))
    }).collect()
}

fn normalize_code(text: &str) -> String {
    let mut s = text.trim().to_string();
    if let Some(ln) = s.lines().map(|l| l.trim()).find(|l| !l.is_empty()) { s = ln.to_string(); }
    let trim_c: &[char] = &['`', '"', '\'', '.', ',', ';', ':', '(', ')', '[', ']', '{', '}', ' '];
    s.trim_matches(trim_c).to_ascii_lowercase()
}
fn grade_code(pred: &str, gold: &str) -> (bool, bool) {
    let np = normalize_code(pred); let ng = normalize_code(gold);
    (np == ng, np.contains(&ng))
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
fn wilson_ci_95(hits: usize, n: usize) -> (f64, f64) {
    if n == 0 { return (0.0, 0.0); }
    let z = 1.959963984540054f64; let nf = n as f64; let p = hits as f64 / nf; let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (p + z2 / (2.0 * nf)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / nf) + z2 / (4.0 * nf * nf)).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}
fn mcnemar_exact_p(a_pass: &[bool], b_pass: &[bool]) -> (usize, usize, f64) {
    let (mut n10, mut n01) = (0usize, 0usize);
    for (&a, &b) in a_pass.iter().zip(b_pass.iter()) { if a && !b { n10 += 1; } else if !a && b { n01 += 1; } }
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

fn compile_chunk_zrk3(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, ch: &M5bChunk) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{}", ch.text), true);
    if toks.len() > 256 { toks.truncate(256); }
    let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, ch.chunk_id as u32, 1, 0, ch.t_valid as u64, u64::MAX);
    ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    pids
}

fn capture_q_l5(ink: &mut Inkling, home: SessionId, q: &str) -> Vec<(Vec<f32>, Vec<f32>)> {
    let s = ink.new_session(2048).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len()); let head = qt.len() - n_tail;
    if head > 0 { ink.prefill(&qt[..head]).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i; ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "d3_ql5");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    qs
}

/// Build realistic K=4 mounted pages: gold chunk + top 3 colliding ledger distractors scored by HybridRouterV2!
fn build_mounted_set_k4(
    router: &HybridRouterV2, zb: &LiveZrk3Bank, c2p: &HashMap<i64, Vec<usize>>,
    ep: &M5bEpisode, ql5: &[(Vec<f32>, Vec<f32>)], q_toks: &[u32],
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let mut mask = vec![false; zb.n_pages];
    for &cid in &ep.bank_chunk_ids { if let Some(ps) = c2p.get(&cid) { for &p in ps { mask[p] = true; } } }
    let ds = router.dense_l5.as_ref().unwrap().score_pages(ql5, Some(&mask));
    let mut dv: Vec<f32> = ds.iter().enumerate().filter(|&(p, &v)| mask[p] && v.is_finite()).map(|(_, &v)| v).collect();
    dv.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let bg = if dv.is_empty() { 0.0 } else { dv[dv.len() / 2] };
    let ls = router.sparse.score_query(&ep.prompt, q_toks, Some(&mask), false, 1.25);

    let mut scs: Vec<(i64, f32)> = ep.bank_chunk_ids.iter().map(|&cid| {
        let mut best = f32::NEG_INFINITY;
        for &p in &c2p[&cid] {
            let v = (if ds[p].is_finite() { 10.0 * (ds[p] - bg) } else { 0.0 }) + ls[p];
            if v > best { best = v; }
        }
        (cid, best)
    }).collect();
    scs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Take top K_MOUNT_DOCS ensuring gold is always included alongside top colliding distractors!
    let mut sel: Vec<(i64, f32)> = scs.iter().copied().take(K_MOUNT_DOCS).collect();
    if !sel.iter().any(|x| x.0 == ep.gold_chunk_id) {
        if let Some(g) = scs.iter().copied().find(|x| x.0 == ep.gold_chunk_id) {
            let last = sel.len() - 1;
            sel[last] = g;
        }
    }
    let smax = sel.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel.iter().map(|&(_, s)| (TAU_R_DOC * (s - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);

    let (mut pages, mut log_pis, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for (&(cid, _), &e) in sel.iter().zip(exps.iter()) {
        let pi_d = e / z;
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

#[derive(Clone, Copy)]
enum MergerArm {
    BaseNoMem,
    BayesLogPi,
    SinkReallocVSink,
    SinkReallocVSinkBos0,
    TailRealloc,
}

impl MergerArm {
    fn name(&self) -> &'static str {
        match self {
            MergerArm::BaseNoMem => "Base_NoMem",
            MergerArm::BayesLogPi => "BayesLogPi",
            MergerArm::SinkReallocVSink => "SinkRealloc_VSink",
            MergerArm::SinkReallocVSinkBos0 => "SinkRealloc_VSinkBos0",
            MergerArm::TailRealloc => "TailRealloc",
        }
    }
}

fn configure_arm(ink: &Inkling, zb: &LiveZrk3Bank, arm: MergerArm, pages: &[usize], log_pis: &[f32], pis: &[f32]) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.clear();
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.slot_mask = SLOT_MASK_ALL;
    m.rho_max = 0.0;
    m.tau_0 = 0.0;
    m.tail_alpha = 1.0;
    m.record_tail_telem = true;

    match arm {
        MergerArm::BaseNoMem => {
            m.combine_mode = COMBINE_MODE_LSE;
        }
        MergerArm::BayesLogPi => {
            m.combine_mode = COMBINE_MODE_LSE;
            let biases: Vec<f32> = log_pis.iter().map(|&lp| B0_BAYES + lp).collect();
            let vtoks: Vec<u32> = pages.iter().map(|&p| zb.metas[p].n_toks).collect();
            m.mount_q8_pages(pages, &vtoks, &biases, pis);
        }
        MergerArm::SinkReallocVSink => {
            m.combine_mode = COMBINE_MODE_SINK_REALLOC;
            let vtoks: Vec<u32> = pages.iter().map(|&p| zb.metas[p].n_toks).collect();
            m.mount_q8_pages(pages, &vtoks, log_pis, pis);
        }
        MergerArm::SinkReallocVSinkBos0 => {
            m.combine_mode = COMBINE_MODE_SINK_BOS_REALLOC;
            let vtoks: Vec<u32> = pages.iter().map(|&p| zb.metas[p].n_toks).collect();
            m.mount_q8_pages(pages, &vtoks, log_pis, pis);
        }
        MergerArm::TailRealloc => {
            m.combine_mode = COMBINE_MODE_TAIL_REALLOC;
            let vtoks: Vec<u32> = pages.iter().map(|&p| zb.metas[p].n_toks).collect();
            m.mount_q8_pages(pages, &vtoks, log_pis, pis);
        }
    }
}

/// Step query suffix tokens one-by-one (so ALL 5 mergers use the EXACT same `k_attn_combine_membank_tail` kernel!),
/// capture first-answer logits + 8-layer telemetry at the final query token, then greedy-decode `max_new` tokens.
fn step_query_and_decode(
    ink: &mut Inkling,
    pos0: usize,
    q_toks: &[u32],
    max_new: usize,
) -> (String, Vec<f32>, Vec<inkling::membank::HeadTailTelemetry>, usize, bool) {
    let eos_id = ink.eos();
    let mut pos = pos0;
    for (qi, &qt) in q_toks.iter().enumerate() {
        ink.eng.set_tokens(pos, &[qt]);
        wait_ok(&ink.eng.step(pos, qi + 1 == q_toks.len(), false), "d3_qstep");
        pos += 1;
    }
    let lg0 = ink.eng.logits().to_vec();
    let telem = ink.eng.membank.borrow().as_ref().unwrap().read_tail_telemetry();

    let mut nt = argmax_f32(&lg0);
    let mut gids = Vec::with_capacity(max_new);
    let mut stopped = false;
    for _ in 0..max_new {
        if nt == eos_id || nt == TOKEN_EOS_M5B { stopped = true; break; }
        gids.push(nt);
        if gids.len() >= max_new { break; }
        ink.eng.set_tokens(pos, &[nt]);
        wait_ok(&ink.eng.step(pos, true, false), "d3_dstep");
        pos += 1;
        nt = argmax_f32(&ink.eng.logits());
    }
    let mut text = String::new();
    for &id in &gids { if !ink.tk.is_special(id) { text.push_str(&String::from_utf8_lossy(&ink.tk.decode_bytes(id))); } }
    (text.trim().to_string(), lg0, telem, gids.len(), !stopped && gids.len() >= max_new)
}

#[derive(Default)]
struct ArmPosStats {
    mem_ex: usize, mem_co: usize, mem_hc: usize,
    live_ex: usize, live_co: usize, live_hc: usize,
    pass_mem_ex: Vec<bool>, pass_mem_co: Vec<bool>, pass_live_ex: Vec<bool>,
    live_kls: Vec<f64>,
    p_mem_mem: Vec<f64>, p_mem_live: Vec<f64>,
    p_budget_sum: f64, p_vsink_sum: [f64; 8], p_bos0_sum: [f64; 8], p_tail_sum: [f64; 8], p_rec_sum: [f64; 8],
    telem_n: usize,
}

fn main() {
    let t_global = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = env_or("PHLO_SCRATCH_DIR", ".");
    let m5a_dir = env_or("PHLO_M5A_DIR", &format!("{scratch_dir}/track_m5a_memengine_v2"));
    let m5b_dir = env_or("PHLO_M5B_DIR", &format!("{scratch_dir}/track_m5b_loopsynapse"));
    let m6a_dir = env_or("PHLO_M6A_DIR", &format!("{scratch_dir}/track_m6a_preP0_carved_tail"));
    let m5a = PathBuf::from(&m5a_dir);
    let m5b = PathBuf::from(&m5b_dir);
    let m6a = PathBuf::from(&m6a_dir);
    fs::create_dir_all(m6a.join("results")).unwrap();

    let prose = load_prose_chunks(&m5a.join("livingbench_phlo_corpus.tsv"));
    let eval_bank_raw: Vec<M5bChunk> = fs::read_to_string(m5b.join("data/eval_bank.jsonl")).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        M5bChunk { chunk_id: j_i64(o, "chunk_id"), t_valid: j_opt_i64(o, "t_valid").unwrap_or(10), text: j_str(o, "text") }
    }).collect();
    let eval_eps: Vec<M5bEpisode> = fs::read_to_string(m5b.join("data/eval_episodes.jsonl")).unwrap().lines().filter(|l| !l.trim().is_empty()).enumerate().filter_map(|(idx, l)| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        if j_str(o, "family").starts_with("escalation") && j_bool(o, "needs_verbatim") {
            let eid = o.get("episode_id").map(|x| x.as_str().to_string()).unwrap_or_else(|| format!("ep_{idx:04}"));
            Some(M5bEpisode { ep_id: eid, prompt: j_str(o, "prompt"), answer: j_str(o, "answer"), gold_chunk_id: j_opt_i64(o, "gold_chunk_id").unwrap_or(-1), bank_chunk_ids: j_i64_vec(o, "bank_chunk_ids") })
        } else { None }
    }).take(N_EPS_PER_POS).collect();
    assert_eq!(eval_eps.len(), N_EPS_PER_POS);

    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 10240, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);

    // Compile all needed H-M5b ZRK3 chunks + HybridRouterV2
    let mut needed: HashSet<i64> = HashSet::new();
    for ep in &eval_eps { for &c in &ep.bank_chunk_ids { needed.insert(c); } }
    let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    for ch in &eval_bank_raw {
        if needed.contains(&ch.chunk_id) {
            c2p.insert(ch.chunk_id, compile_chunk_zrk3(&mut ink, home, &mut zb, ch));
        }
    }
    let router = HybridRouterV2::build(&zb, &ink.tk, true, false, false, 4, 1.0, false);

    // Pre-route K=4 mounted pages + Bayesian priors once per episode (identical across all 4 context lengths & all 5 arms!)
    let mut ep_mounts: Vec<(Vec<usize>, Vec<f32>, Vec<f32>)> = Vec::with_capacity(N_EPS_PER_POS);
    for ep in &eval_eps {
        let ql5 = capture_q_l5(&mut ink, home, &ep.prompt);
        let qt = ink.encode(&ep.prompt, false);
        ep_mounts.push(build_mounted_set_k4(&router, &zb, &c2p, ep, &ql5, &qt));
    }

    let sys_hdr = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory, alongside recent session notes. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>Prior session archive logs:\n";
    let sys_toks = ink.encode(sys_hdr, true);
    let prose_toks: Vec<Vec<u32>> = prose.iter().map(|s| ink.encode(s, false)).collect();

    // Exact 0.0e0 parity check at pos = 2048 (where p_tail_live > 0!)
    let parity_pos2048_diff = {
        let mut pref = sys_toks.clone();
        let mut pi = 0usize;
        while pref.len() < 2049 { pref.extend_from_slice(&prose_toks[pi]); pi = (pi + 1) % prose_toks.len(); }
        pref.truncate(2049);
        let s_p = ink.new_session(10240).unwrap(); ink.switch(s_p).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill(&pref[..2048]).unwrap();

        let sa = ink.fork_session(s_p, 10240).unwrap(); ink.switch(sa).unwrap();
        { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.clear(); m.record_tail_telem = false; m.combine_mode = COMBINE_MODE_LSE; }
        ink.eng.set_tokens(2048, &[pref[2048]]);
        wait_ok(&ink.eng.step(2048, true, false), "p2048_stock");
        let lg_stock = ink.eng.logits().to_vec();
        ink.switch(home).unwrap(); ink.drop_session(sa).unwrap();

        let sb = ink.fork_session(s_p, 10240).unwrap(); ink.switch(sb).unwrap();
        { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.clear(); m.record_tail_telem = true; m.combine_mode = COMBINE_MODE_TAIL_REALLOC; }
        ink.eng.set_tokens(2048, &[pref[2048]]);
        wait_ok(&ink.eng.step(2048, true, false), "p2048_tail_masked");
        let lg_tm = ink.eng.logits().to_vec();
        let tchk = ink.eng.membank.borrow().as_ref().unwrap().read_tail_telemetry();
        let max_sum_err = tchk.iter().map(|t| (t.p_vsink + t.p_bos0 + t.p_tail_live + t.p_recent_live - 1.0).abs()).fold(0.0f32, f32::max);
        { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.record_tail_telem = false; m.combine_mode = COMBINE_MODE_LSE; }
        ink.switch(home).unwrap(); ink.drop_session(sb).unwrap(); ink.drop_session(s_p).unwrap();
        let d = lg_stock.iter().zip(lg_tm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[D3 Parity Gate @ pos=2048] masked_TailRealloc_vs_stock_diff={d:.1e} | max|sum_4reg - 1|={max_sum_err:.2e}");
        assert_eq!(d, 0.0, "TailRealloc masked parity at pos=2048 must be 0.0!");
        assert!(max_sum_err < 1e-5);
        d
    };

    let arms = [
        MergerArm::BaseNoMem,
        MergerArm::BayesLogPi,
        MergerArm::SinkReallocVSink,
        MergerArm::SinkReallocVSinkBos0,
        MergerArm::TailRealloc,
    ];
    let mut trace_w = BufWriter::new(File::create(m6a.join("results/d3_tail_realloc_traces.jsonl")).unwrap());
    let mut pos_jsons = Vec::new();

    for &target_pos in &POS_GRID {
        let t_pos = Instant::now();
        let mut stats: Vec<ArmPosStats> = (0..arms.len()).map(|_| ArmPosStats::default()).collect();

        for (ei, ep) in eval_eps.iter().enumerate() {
            // Deterministic fresh live-window canary code embedded at ~128 tokens before query (strictly d < 1024!)
            let h1 = ((ei * 7919 + target_pos * 131 + 0xA531) & 0xFFFF) as u16;
            let h2 = ((ei * 4999 + target_pos * 97 + 0x3C79) & 0xFFFF) as u16;
            let live_code = format!("CNRY-{h1:04x}-{h2:04x}");
            let live_note = format!("\n[Live Local Session Note] Active local canary token for this session is `{live_code}`.\n\n");
            let live_note_toks = ink.encode(&live_note, false);

            // Build exact ~target_pos prefix: distant messy prose + live_note at (target_pos - 128) + recent messy prose (~100 toks)
            let mut pref = sys_toks.clone();
            let mut pi = (ei * 7 + target_pos / 512) % prose_toks.len();
            let pre_note_len = target_pos.saturating_sub(140);
            while pref.len() < pre_note_len {
                pref.extend_from_slice(&prose_toks[pi]);
                pi = (pi + 1) % prose_toks.len();
            }
            pref.truncate(pre_note_len);
            pref.extend_from_slice(&live_note_toks);
            while pref.len() < target_pos {
                pref.extend_from_slice(&prose_toks[pi]);
                pi = (pi + 1) % prose_toks.len();
            }
            pref.truncate(target_pos);

            // Prefill the long context ONCE with memory OFF!
            let s_pref = ink.new_session(10240).unwrap(); ink.switch(s_pref).unwrap();
            { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.clear(); m.record_tail_telem = false; m.combine_mode = COMBINE_MODE_LSE; }
            ink.prefill(&pref).unwrap();
            let pref_len = ink.fed();

            let q_mem_toks = ink.encode(&format!("\n\nQuestion: {}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
            let q_live_toks = ink.encode("\n\nQuestion: From the live local session note above, output strictly the active local canary token.<|end_message|><|message_model|><|content_text|>", true);
            let (ref pages, ref log_pis, ref pis) = ep_mounts[ei];

            // Run Task A (Mounted Gold + 3 Colliding Distractors) and Task B (Non-Memory Live-Window Preservation) for all 5 arms
            let mut base_live_lg: Option<Vec<f32>> = None;
            for (ai, &arm) in arms.iter().enumerate() {
                // --- Task A: External Memory Recall ---
                let sa = ink.fork_session(s_pref, 10240).unwrap(); ink.switch(sa).unwrap();
                configure_arm(&ink, &zb, arm, pages, log_pis, pis);
                let (ans_m, _lg_m, tel_m, ng_m, hc_m) = step_query_and_decode(&mut ink, pref_len, &q_mem_toks, 16);
                { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.clear(); m.record_tail_telem = false; m.combine_mode = COMBINE_MODE_LSE; }
                ink.switch(home).unwrap(); ink.drop_session(sa).unwrap();

                let (ex_m, co_m) = grade_code(&ans_m, &ep.answer);
                let st = &mut stats[ai];
                if ex_m { st.mem_ex += 1; }
                if co_m { st.mem_co += 1; }
                if hc_m { st.mem_hc += 1; }
                st.pass_mem_ex.push(ex_m); st.pass_mem_co.push(co_m);
                let pm_mean: f64 = tel_m.iter().map(|t| t.p_mem as f64).sum::<f64>() / tel_m.len() as f64;
                st.p_mem_mem.push(pm_mean);
                for fi in 0..8 {
                    for h in 0..24 {
                        let t = tel_m[fi * 24 + h];
                        st.p_vsink_sum[fi] += t.p_vsink as f64;
                        st.p_bos0_sum[fi] += t.p_bos0 as f64;
                        st.p_tail_sum[fi] += t.p_tail_live as f64;
                        st.p_rec_sum[fi] += t.p_recent_live as f64;
                        st.p_budget_sum += t.p_budget as f64;
                    }
                }
                st.telem_n += 1;

                writeln!(
                    trace_w,
                    "{{\"pos\": {target_pos}, \"id\": \"{}\", \"task\": \"mem_recall\", \"arm\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {ng_m}, \"hit_cap\": {hc_m}, \"p_mem_mean\": {pm_mean:.4}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {ex_m}, \"pass_contains\": {co_m}}}",
                    ep.ep_id, arm.name(), pref_len + q_mem_toks.len(), json_esc(&ans_m), json_esc(&ep.answer)
                ).unwrap();

                // --- Task B: Non-Memory Live-Window Preservation (fresh canary at d~128 < 1024, irrelevant ZRK3 mounted!) ---
                let sb = ink.fork_session(s_pref, 10240).unwrap(); ink.switch(sb).unwrap();
                configure_arm(&ink, &zb, arm, pages, log_pis, pis);
                let (ans_l, lg_l, tel_l, ng_l, hc_l) = step_query_and_decode(&mut ink, pref_len, &q_live_toks, 14);
                { let mut mb = ink.eng.membank.borrow_mut(); let m = mb.as_mut().unwrap(); m.clear(); m.record_tail_telem = false; m.combine_mode = COMBINE_MODE_LSE; }
                ink.switch(home).unwrap(); ink.drop_session(sb).unwrap();

                let kl = if ai == 0 {
                    base_live_lg = Some(lg_l);
                    0.0
                } else {
                    kl_vocab_softcap(base_live_lg.as_ref().unwrap(), &lg_l, softcap)
                };
                let (ex_l, co_l) = grade_code(&ans_l, &live_code);
                let st = &mut stats[ai];
                if ex_l { st.live_ex += 1; }
                if co_l { st.live_co += 1; }
                if hc_l { st.live_hc += 1; }
                st.pass_live_ex.push(ex_l);
                st.live_kls.push(kl);
                let pl_mean: f64 = tel_l.iter().map(|t| t.p_mem as f64).sum::<f64>() / tel_l.len() as f64;
                st.p_mem_live.push(pl_mean);

                writeln!(
                    trace_w,
                    "{{\"pos\": {target_pos}, \"id\": \"{}\", \"task\": \"live_window\", \"arm\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {ng_l}, \"hit_cap\": {hc_l}, \"p_mem_mean\": {pl_mean:.4}, \"kl_vs_base\": {kl:.6}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass\": {ex_l}, \"pass_contains\": {co_l}}}",
                    ep.ep_id, arm.name(), pref_len + q_live_toks.len(), json_esc(&ans_l), json_esc(&live_code)
                ).unwrap();
            }
            ink.drop_session(s_pref).unwrap();
        }
        trace_w.flush().unwrap();

        // Summarize live 4-region Metal telemetry from Base_NoMem (exact unperturbed live attention across all 8 Global-NoPE layers!)
        let b0 = &stats[0];
        let denom_l = (b0.telem_n * 24) as f64;
        let denom_all = (b0.telem_n * 8 * 24) as f64;
        let mean_vs: f64 = b0.p_vsink_sum.iter().sum::<f64>() / denom_all;
        let mean_b0: f64 = b0.p_bos0_sum.iter().sum::<f64>() / denom_all;
        let mean_tl: f64 = b0.p_tail_sum.iter().sum::<f64>() / denom_all;
        let mean_rc: f64 = b0.p_rec_sum.iter().sum::<f64>() / denom_all;
        let slot_names = ["PreL5", "P0L11", "P0L17", "Coda23", "P1L11", "P1L17", "P2L11", "P2L17"];

        eprintln!("\n=== DELIVERABLE 3 @ pos={target_pos} (N={N_EPS_PER_POS}, {:.1}s) ===", t_pos.elapsed().as_secs_f64());
        eprintln!(
            "  [Live 4-Region Metal Telemetry (8 Global-NoPE layers)] p_vsink={mean_vs:.4} p_bos0={mean_b0:.4} (sink_tot={:.4}) | p_tail={mean_tl:.4} (TailRealloc budget={:.4}) | p_recent={mean_rc:.4}",
            mean_vs + mean_b0, mean_vs + mean_b0 + mean_tl
        );
        let mut layer_jsons = Vec::new();
        for fi in 0..8 {
            let (vs, bo, tl, rc) = (b0.p_vsink_sum[fi]/denom_l, b0.p_bos0_sum[fi]/denom_l, b0.p_tail_sum[fi]/denom_l, b0.p_rec_sum[fi]/denom_l);
            layer_jsons.push(format!("\"{}\": {{\"p_vsink\": {vs:.4}, \"p_bos0\": {bo:.4}, \"p_tail_live\": {tl:.4}, \"p_recent_live\": {rc:.4}}}", slot_names[fi]));
        }

        let mut arm_jsons = Vec::new();
        for (ai, arm) in arms.iter().enumerate() {
            let s = &stats[ai];
            let m_ex = s.mem_ex as f64 / N_EPS_PER_POS as f64;
            let m_co = s.mem_co as f64 / N_EPS_PER_POS as f64;
            let l_ex = s.live_ex as f64 / N_EPS_PER_POS as f64;
            let (wm_lo, wm_hi) = wilson_ci_95(s.mem_ex, N_EPS_PER_POS);
            let (wl_lo, wl_hi) = wilson_ci_95(s.live_ex, N_EPS_PER_POS);
            eprintln!(
                "  {:<22} | MEM_ex={:2}/{N_EPS_PER_POS} ({:.4} [{:.3},{:.3}]) cont={:2}/{N_EPS_PER_POS} (p_mem={:.3}) | LIVE_win={:2}/{N_EPS_PER_POS} ({:.4} [{:.3},{:.3}]) KL={:.5} (p95={:.5}, p_mem={:.3}) | hc=({},{})",
                arm.name(), s.mem_ex, m_ex, wm_lo, wm_hi, s.mem_co, mean(&s.p_mem_mem),
                s.live_ex, l_ex, wl_lo, wl_hi, mean(&s.live_kls), pct(&s.live_kls, 0.95), mean(&s.p_mem_live), s.mem_hc, s.live_hc
            );
            arm_jsons.push(format!(
                "      \"{}\": {{\"mem_exact_hits\": {}, \"mem_exact_acc\": {m_ex:.4}, \"mem_exact_wilson95\": [{wm_lo:.4}, {wm_hi:.4}], \"mem_contains_hits\": {}, \"mem_contains_acc\": {m_co:.4}, \"mem_p_mem_mean\": {:.4}, \"mem_hit_cap\": {}, \"live_window_exact_hits\": {}, \"live_window_exact_acc\": {l_ex:.4}, \"live_window_wilson95\": [{wl_lo:.4}, {wl_hi:.4}], \"live_window_contains_hits\": {}, \"live_window_kl_mean\": {:.6}, \"live_window_kl_p95\": {:.6}, \"live_window_p_mem_mean\": {:.4}, \"live_hit_cap\": {}}}",
                arm.name(), s.mem_ex, s.mem_co, mean(&s.p_mem_mem), s.mem_hc,
                s.live_ex, s.live_co, mean(&s.live_kls), pct(&s.live_kls, 0.95), mean(&s.p_mem_live), s.live_hc
            ));
        }
        let (tr_vs_sv_10, tr_vs_sv_01, tr_vs_sv_p) = mcnemar_exact_p(&stats[4].pass_mem_ex, &stats[2].pass_mem_ex);
        let (tr_vs_sb_10, tr_vs_sb_01, tr_vs_sb_p) = mcnemar_exact_p(&stats[4].pass_mem_ex, &stats[3].pass_mem_ex);
        let (tr_vs_bl_10, tr_vs_bl_01, tr_vs_bl_p) = mcnemar_exact_p(&stats[4].pass_mem_ex, &stats[1].pass_mem_ex);
        let (lv_tr_bl_10, lv_tr_bl_01, lv_tr_bl_p) = mcnemar_exact_p(&stats[4].pass_live_ex, &stats[1].pass_live_ex);
        eprintln!(
            "  [McNemar @ pos={target_pos}] MEM: TailRealloc vs SinkVSink=({tr_vs_sv_10},{tr_vs_sv_01}) p={tr_vs_sv_p:.4} | vs SinkBos0=({tr_vs_sb_10},{tr_vs_sb_01}) p={tr_vs_sb_p:.4} | vs BayesLogPi=({tr_vs_bl_10},{tr_vs_bl_01}) p={tr_vs_bl_p:.4} || LIVE: Tail vs Bayes=({lv_tr_bl_10},{lv_tr_bl_01}) p={lv_tr_bl_p:.4}"
        );
        pos_jsons.push(format!(
            "    \"{target_pos}\": {{\n      \"elapsed_s\": {:.1},\n      \"n_episodes\": {N_EPS_PER_POS},\n      \"live_telemetry_all8_mean\": {{\"p_vsink\": {mean_vs:.4}, \"p_bos0\": {mean_b0:.4}, \"p_sink_total\": {:.4}, \"p_tail_live\": {mean_tl:.4}, \"p_tail_budget\": {:.4}, \"p_recent_live\": {mean_rc:.4}}},\n      \"live_telemetry_by_layer\": {{{}}},\n      \"mcnemar\": {{\"mem_tail_vs_sink_vsink\": {{\"n10\": {tr_vs_sv_10}, \"n01\": {tr_vs_sv_01}, \"p_exact\": {tr_vs_sv_p:.6}}}, \"mem_tail_vs_sink_bos0\": {{\"n10\": {tr_vs_sb_10}, \"n01\": {tr_vs_sb_01}, \"p_exact\": {tr_vs_sb_p:.6}}}, \"mem_tail_vs_bayes\": {{\"n10\": {tr_vs_bl_10}, \"n01\": {tr_vs_bl_01}, \"p_exact\": {tr_vs_bl_p:.6}}}, \"live_tail_vs_bayes\": {{\"n10\": {lv_tr_bl_10}, \"n01\": {lv_tr_bl_01}, \"p_exact\": {lv_tr_bl_p:.6}}}}},\n      \"arms\": {{\n{}\n      }}\n    }}",
            t_pos.elapsed().as_secs_f64(),
            mean_vs + mean_b0, mean_vs + mean_b0 + mean_tl,
            layer_jsons.join(", "),
            arm_jsons.join(",\n")
        ));
    }

    let full_json = format!(
        "{{\n  \"deliverable\": \"H_M6a_Deliverable_3_LongContext_SinkRealloc_and_TailRealloc\",\n  \"model\": \"{model_path}\",\n  \"cost_usd\": 0.0,\n  \"total_elapsed_s\": {:.1},\n  \"traces_path\": \"{m6a_dir}/results/d3_tail_realloc_traces.jsonl\",\n  \"parity_gate_pos2048_masked_diff\": {parity_pos2048_diff:.6e},\n  \"n_episodes_per_pos\": {N_EPS_PER_POS},\n  \"k_mounted_docs\": {K_MOUNT_DOCS},\n  \"by_pos\": {{\n{}\n  }}\n}}\n",
        t_global.elapsed().as_secs_f64(),
        pos_jsons.join(",\n")
    );
    fs::write(m6a.join("results/d3_tail_realloc.json"), full_json).unwrap();
    eprintln!("[Deliverable 3 COMPLETE] Saved results/d3_tail_realloc.json (total {:.1}s)", t_global.elapsed().as_secs_f64());
}
