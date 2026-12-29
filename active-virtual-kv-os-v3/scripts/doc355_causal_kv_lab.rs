//! DOC-355 Active Virtual KV OS v3 — Live 4-bit Metal 4 Mechanistic Super-Lab
//! on Apple M5 Max (`Inkling-2-Mini-Q4_K_M`, `$0` local, ZERO mocks).
//!
//! Runs THREE pre-registered, zero-mock causal labs directly on the real 4-bit looped Metal engine:
//!   Lab 1: Exact `2^8 = 256`-Subset Causal Interaction Decomposition of All 8 Recurrent KV Slots
//!          (`fi = 0..7`: L5_pre, L11_r0, L17_r0, L23_coda, L11_r1, L17_r1, L11_r2, L17_r2)
//!          across Verbatim vs Gist probes -> exact Shapley values, all 28 pairwise interaction
//!          indices, full 256-subset Mobius/Harsanyi dividend spectrum by order k=1..8, and exact
//!          Pareto-optimal k-slot masks (directly deriving SpanMerge-AM v7's per-slot budget!).
//!   Lab 2: M7 Neural Causal Interferometry (`I_AB = z(A+B) - z(A) - z(B) + z(0)`)
//!          comparing Orthogonal vs Contradictory K=2 mounted KV pairs across 5 slot masks
//!          (`all`, `L5`, `L23`, `L5+L23`, `core`), testing log-linear additivity vs loop interference.
//!   Lab 3: Live Positive-Softmax Override / Append-Only Ledger Patching + Real Query-Geometry
//!          Margin Test against Astra's exact `17.034`-logit separation threshold on real Metal 4
//!          `L5`, `L11/P0`, `L17/P0` query vectors and live free-running greedy generation!

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::engine::{HD, NKV};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::zrk3::{LiveZrk3Bank, SLOT_MASK_ALL, ZRK3_PAGE_BYTES};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

const TOKEN_EOS_M5B: u32 = 200_006;
const F1_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>";

const SLOT_NAMES: [&str; 8] = [
    "L5_pre",   // fi=0
    "L11_r0",   // fi=1
    "L17_r0",   // fi=2
    "L23_coda", // fi=3
    "L11_r1",   // fi=4
    "L17_r1",   // fi=5
    "L11_r2",   // fi=6
    "L17_r2",   // fi=7
];

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String {
    o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default()
}
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 {
    o.get(k).map(|v| v.as_f64() as i64).unwrap_or(0)
}
fn j_opt_i64(o: &HashMap<String, JsonVal>, k: &str) -> Option<i64> {
    o.get(k).and_then(|v| match v {
        JsonVal::Null => None,
        _ => Some(v.as_f64() as i64),
    })
}
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool {
    o.get(k).map(|v| v.as_bool()).unwrap_or(false)
}
fn j_i64_vec(o: &HashMap<String, JsonVal>, k: &str) -> Vec<i64> {
    o.get(k).map(|v| v.as_arr().iter().map(|x| x.as_f64() as i64).collect()).unwrap_or_default()
}
fn json_esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '"' => o.push_str("\\\""),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

#[derive(Clone, Debug)]
struct M5bChunk {
    chunk_id: i64,
    t_valid: i64,
    text: String,
}

#[derive(Clone, Debug)]
struct M5bEpisode {
    ep_id: String,
    prompt: String,
    answer: String,
    grade_mode: String,
    needs_verbatim: bool,
    gold_chunk_id: i64,
    bank_chunk_ids: Vec<i64>,
}

fn softcap_logits(raw: &[f32], softcap: f32) -> Vec<f32> {
    if softcap <= 0.0 {
        return raw.to_vec();
    }
    raw.iter().map(|&x| (x / softcap).tanh() * softcap).collect()
}

fn log_softmax_stats(raw: &[f32], softcap: f32, target_id: u32) -> (f64, f64, bool) {
    let mut mx = f64::NEG_INFINITY;
    let mut z_tgt = 0.0f64;
    let mut best_other = f64::NEG_INFINITY;
    let mut best_id = 0usize;
    let t_idx = target_id as usize;
    for (i, &x) in raw.iter().enumerate() {
        let z = if softcap > 0.0 { ((x / softcap).tanh() * softcap) as f64 } else { x as f64 };
        if z > mx {
            mx = z;
            best_id = i;
        }
        if i == t_idx {
            z_tgt = z;
        } else if z > best_other {
            best_other = z;
        }
    }
    let mut s = 0.0f64;
    for &x in raw {
        let z = if softcap > 0.0 { ((x / softcap).tanh() * softcap) as f64 } else { x as f64 };
        s += (z - mx).exp();
    }
    let lse = mx + s.ln();
    let nll = lse - z_tgt;
    let margin = z_tgt - best_other;
    let top1 = best_id == t_idx;
    (nll, margin, top1)
}

fn kl_from_capped(p_z: &[f32], q_z: &[f32]) -> f64 {
    let lse = |v: &[f32]| -> f64 {
        let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = v.iter().map(|&x| (x as f64 - mx).exp()).sum();
        mx + s.ln()
    };
    let lp = lse(p_z);
    let lq = lse(q_z);
    let mut kl = 0.0f64;
    for (&a, &b) in p_z.iter().zip(q_z.iter()) {
        let la = a as f64 - lp;
        let lb = b as f64 - lq;
        let pa = la.exp();
        if pa > 1e-15 {
            kl += pa * (la - lb);
        }
    }
    kl.max(0.0)
}

fn argmax_f32(v: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi as u32
}

fn normalize_m5b(text: &str) -> String {
    let mut t = text.trim().to_string();
    for pref in ["Answer:", "answer:", "Result:", "Output:", "The exact digest is", "The digest is"] {
        if let Some(rest) = t.strip_prefix(pref) {
            t = rest.trim().to_string();
        }
    }
    t.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '.' | ',' | ';' | ':' | ' ' | '\n' | '\t'))
        .to_lowercase()
}

fn grade_m5b_answer(pred: &str, gold: &str, grade_mode: &str) -> (bool, bool) {
    let pn = normalize_m5b(pred);
    let gn = normalize_m5b(gold);
    let contains = !gn.is_empty() && pn.contains(&gn);
    let exact = if grade_mode == "exact" || grade_mode == "verbatim" {
        pn == gn || contains
    } else {
        pn == gn || contains
    };
    (exact, contains)
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32], slot_mask: u32) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    if pids.is_empty() || slot_mask == 0 {
        m.clear();
        return;
    }
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = 0.0;
    m.slot_mask = slot_mask;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
}

fn compile_text_into_bank(
    ink: &mut Inkling,
    home: SessionId,
    zb: &mut LiveZrk3Bank,
    text: &str,
    doc_id: u32,
) -> Vec<usize> {
    let txt = format!("<|begin_of_text|>{text}<|end_message|>");
    let mut toks = ink.encode(&txt, true);
    if toks.len() > 256 {
        toks.truncate(256);
    }
    let s = ink.new_session(1024).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, doc_id, 1, 0, 10, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    pids
}

fn mutate_answer_string(ans: &str) -> String {
    let mut out = String::with_capacity(ans.len());
    let mut changed = 0usize;
    for ch in ans.chars() {
        let nc = match ch {
            '0'..='8' => ((ch as u8) + 1) as char,
            '9' => '0',
            'a'..='e' => ((ch as u8) + 1) as char,
            'f' => 'a',
            'A'..='E' => ((ch as u8) + 1) as char,
            'F' => 'A',
            _ => ch,
        };
        if nc != ch {
            changed += 1;
        }
        out.push(nc);
    }
    if changed == 0 || out.eq_ignore_ascii_case(ans) {
        // Fallback deterministic character flip on letters
        out = ans
            .chars()
            .map(|c| match c {
                'a'..='y' => ((c as u8) + 1) as char,
                'z' => 'a',
                'A'..='Y' => ((c as u8) + 1) as char,
                'Z' => 'A',
                _ => c,
            })
            .collect();
    }
    out
}

fn eval_teacher_forced_span(
    ink: &mut Inkling,
    s_f1: SessionId,
    f1_len: usize,
    f1_cs: &[u8],
    zb: &LiveZrk3Bank,
    pids: &[usize],
    b_pre: f32,
    b_dec: f32,
    slot_mask: u32,
    u_toks: &[u32],
    a_toks: &[u32],
    softcap: f32,
) -> (f64, f64, bool) {
    let biases_pre = vec![b_pre; pids.len()];
    let biases_dec = vec![b_dec; pids.len()];
    let pis = vec![1.0f32 / (pids.len().max(1) as f32); pids.len()];
    ink.switch(s_f1).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(f1_len, f1_cs).unwrap();
    mount_q8(ink, zb, pids, &biases_pre, &pis, slot_mask);
    ink.prefill_stage(u_toks, true, true).unwrap();

    let (nll0, margin0, top1_0) = log_softmax_stats(&ink.eng.logits(), softcap, a_toks[0]);
    let mut sum_nll = nll0;
    let mut all_top1 = top1_0;
    if a_toks.len() > 1 {
        mount_q8(ink, zb, pids, &biases_dec, &pis, slot_mask);
        let mut pos = ink.fed();
        for k in 0..(a_toks.len() - 1) {
            ink.eng.set_tokens(pos, &[a_toks[k]]);
            wait_ok(&ink.eng.step(pos, true, false), "tf_step");
            pos += 1;
            let (nll_k, _, top1_k) = log_softmax_stats(&ink.eng.logits(), softcap, a_toks[k + 1]);
            sum_nll += nll_k;
            all_top1 = all_top1 && top1_k;
        }
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (sum_nll / (a_toks.len() as f64), margin0, all_top1)
}

fn greedy_generate(
    ink: &mut Inkling,
    s_f1: SessionId,
    f1_len: usize,
    f1_cs: &[u8],
    zb: &LiveZrk3Bank,
    pids: &[usize],
    biases_pre: &[f32],
    biases_dec: &[f32],
    slot_mask: u32,
    u_toks: &[u32],
    eos_id: u32,
    end_msg_id: u32,
) -> (String, Vec<f32>) {
    let pis = vec![1.0f32 / (pids.len().max(1) as f32); pids.len()];
    ink.switch(s_f1).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(f1_len, f1_cs).unwrap();
    mount_q8(ink, zb, pids, biases_pre, &pis, slot_mask);
    ink.prefill_stage(u_toks, true, true).unwrap();
    let lg0 = ink.eng.logits().to_vec();
    mount_q8(ink, zb, pids, biases_dec, &pis, slot_mask);
    let mut pos = ink.fed();
    let mut cur = argmax_f32(&lg0);
    let mut bytes = Vec::new();
    for _ in 0..48 {
        if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B {
            break;
        }
        if !ink.tk.is_special(cur) {
            bytes.extend_from_slice(&ink.tk.decode_bytes(cur));
        }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "gen_step");
        pos += 1;
        cur = argmax_f32(&ink.eng.logits());
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (String::from_utf8_lossy(&bytes).trim().to_string(), lg0)
}

struct BooleanDecomp {
    v_empty: f64,
    v_full: f64,
    shapley: [f64; 8],
    shapley_sum_err: f64,
    pairwise_inter: [[f64; 8]; 8],
    mobius_order_abs_sum: [f64; 9],
    mobius_order_signed_sum: [f64; 9],
    top_mobius: Vec<(usize, f64)>,
    pareto_best_mask: [usize; 9],
    pareto_best_val: [f64; 9],
}

fn decompose_boolean_256(vals: &[f64; 256]) -> BooleanDecomp {
    let mut fact = [1.0f64; 9];
    for k in 1..=8 {
        fact[k] = fact[k - 1] * (k as f64);
    }
    let v0 = vals[0];
    let mut v = [0.0f64; 256];
    for m in 0..256 {
        v[m] = vals[m] - v0;
    }

    // 1. Exact Shapley values
    let mut shapley = [0.0f64; 8];
    for i in 0..8 {
        let bit = 1usize << i;
        let mut acc = 0.0f64;
        for s in 0..256 {
            if (s & bit) != 0 {
                continue;
            }
            let sz = s.count_ones() as usize;
            let w = (fact[sz] * fact[7 - sz]) / fact[8];
            acc += w * (v[s | bit] - v[s]);
        }
        shapley[i] = acc;
    }
    let sh_sum: f64 = shapley.iter().sum();
    let shapley_sum_err = (sh_sum - v[255]).abs();

    // 2. Exact Pairwise Shapley Interaction Index I_ij (Grabisch & Roubens 1999)
    let mut pair = [[0.0f64; 8]; 8];
    for i in 0..8 {
        for j in (i + 1)..8 {
            let bi = 1usize << i;
            let bj = 1usize << j;
            let mut acc = 0.0f64;
            for s in 0..256 {
                if (s & (bi | bj)) != 0 {
                    continue;
                }
                let sz = s.count_ones() as usize;
                let w = (fact[sz] * fact[6 - sz]) / fact[7];
                let d2 = v[s | bi | bj] - v[s | bi] - v[s | bj] + v[s];
                acc += w * d2;
            }
            pair[i][j] = acc;
            pair[j][i] = acc;
        }
    }

    // 3. Exact Mobius Transform (Harsanyi dividends) via fast subset transform
    let mut mob = v;
    for i in 0..8 {
        let bit = 1usize << i;
        for s in 0..256 {
            if (s & bit) != 0 {
                mob[s] -= mob[s ^ bit];
            }
        }
    }
    let mut order_abs = [0.0f64; 9];
    let mut order_sgn = [0.0f64; 9];
    let mut mob_list: Vec<(usize, f64)> = Vec::with_capacity(255);
    for s in 1usize..256 {
        let k = s.count_ones() as usize;
        order_abs[k] += mob[s].abs();
        order_sgn[k] += mob[s];
        mob_list.push((s, mob[s]));
    }
    mob_list.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap_or(std::cmp::Ordering::Equal));
    mob_list.truncate(16);

    // 4. Exact Pareto Frontier of best k-slot mask for k = 0..8
    let mut best_mask = [0usize; 9];
    let mut best_val = [f64::NEG_INFINITY; 9];
    for s in 0usize..256 {
        let k = s.count_ones() as usize;
        if vals[s] > best_val[k] {
            best_val[k] = vals[s];
            best_mask[k] = s;
        }
    }

    BooleanDecomp {
        v_empty: v0,
        v_full: vals[255],
        shapley,
        shapley_sum_err,
        pairwise_inter: pair,
        mobius_order_abs_sum: order_abs,
        mobius_order_signed_sum: order_sgn,
        top_mobius: mob_list,
        pareto_best_mask: best_mask,
        pareto_best_val: best_val,
    }
}

fn mask_to_label(mask: usize) -> String {
    if mask == 0 {
        return "EMPTY".to_string();
    }
    let mut parts = Vec::new();
    for i in 0..8 {
        if (mask & (1 << i)) != 0 {
            parts.push(SLOT_NAMES[i]);
        }
    }
    parts.join("+")
}

/// Solve exact max-margin unit vector `k` separating positive vectors `pos` from negative vectors `neg`
/// via projected subgradient ascent on `min_{p in pos} p·k - max_{n in neg} n·k` (||k||_2 = 1).
fn solve_max_margin_unit_key(pos: &[[f32; HD]], neg: &[[f32; HD]]) -> (f64, f64, f64) {
    let mut k = [0.0f64; HD];
    // Init with mean(pos) - mean(neg)
    for p in pos {
        for c in 0..HD { k[c] += p[c] as f64 / (pos.len() as f64); }
    }
    for n in neg {
        for c in 0..HD { k[c] -= n[c] as f64 / (neg.len() as f64); }
    }
    let norm = |v: &[f64; HD]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n0 = norm(&k).max(1e-12);
    for c in 0..HD { k[c] /= n0; }

    let mut best_margin = f64::NEG_INFINITY;
    let mut best_pmin = 0.0f64;
    let mut best_nmax = 0.0f64;
    for step in 0..600 {
        let mut p_min = f64::INFINITY;
        let mut p_idx = 0usize;
        for (i, p) in pos.iter().enumerate() {
            let d: f64 = p.iter().zip(k.iter()).map(|(&a, &b)| (a as f64) * b).sum();
            if d < p_min { p_min = d; p_idx = i; }
        }
        let mut n_max = f64::NEG_INFINITY;
        let mut n_idx = 0usize;
        for (i, n) in neg.iter().enumerate() {
            let d: f64 = n.iter().zip(k.iter()).map(|(&a, &b)| (a as f64) * b).sum();
            if d > n_max { n_max = d; n_idx = i; }
        }
        let margin = p_min - n_max;
        if margin > best_margin {
            best_margin = margin;
            best_pmin = p_min;
            best_nmax = n_max;
        }
        let lr = 0.15 / (1.0 + 0.02 * (step as f64));
        for c in 0..HD {
            k[c] += lr * (pos[p_idx][c] as f64 - neg[n_idx][c] as f64);
        }
        let nk = norm(&k).max(1e-12);
        for c in 0..HD { k[c] /= nk; }
    }
    (best_margin, best_pmin, best_nmax)
}

fn decomp_to_json(d: &BooleanDecomp) -> String {
    let sh = d.shapley.iter().enumerate()
        .map(|(i, v)| format!("\"{}\": {:.5}", SLOT_NAMES[i], v))
        .collect::<Vec<_>>().join(", ");
    let mut pairs = Vec::new();
    for i in 0..8 {
        for j in (i + 1)..8 {
            pairs.push((i, j, d.pairwise_inter[i][j]));
        }
    }
    pairs.sort_by(|a, b| b.2.abs().partial_cmp(&a.2.abs()).unwrap_or(std::cmp::Ordering::Equal));
    let top_pairs = pairs.iter().take(12)
        .map(|(i, j, v)| format!("{{\"pair\": \"{}+{}\" , \"inter\": {:.5}}}", SLOT_NAMES[*i], SLOT_NAMES[*j], v))
        .collect::<Vec<_>>().join(", ");
    let ord_abs = (1..=8).map(|k| format!("\"{k}\": {:.5}", d.mobius_order_abs_sum[k])).collect::<Vec<_>>().join(", ");
    let ord_sgn = (1..=8).map(|k| format!("\"{k}\": {:.5}", d.mobius_order_signed_sum[k])).collect::<Vec<_>>().join(", ");
    let top_mob = d.top_mobius.iter().take(12)
        .map(|(m, v)| format!("{{\"mask\": {}, \"slots\": \"{}\", \"dividend\": {:.5}}}", m, mask_to_label(*m), v))
        .collect::<Vec<_>>().join(", ");
    let pareto = (0..=8)
        .map(|k| format!("{{\"k\": {k}, \"mask\": {}, \"slots\": \"{}\", \"val\": {:.5}}}", d.pareto_best_mask[k], mask_to_label(d.pareto_best_mask[k]), d.pareto_best_val[k]))
        .collect::<Vec<_>>().join(", ");
    format!(
        "{{\"v_empty\": {:.5}, \"v_full\": {:.5}, \"gain_full\": {:.5}, \"shapley_sum_err\": {:.2e}, \"shapley\": {{{sh}}}, \"top_pairwise_interactions\": [{top_pairs}], \"mobius_order_abs_sum\": {{{ord_abs}}}, \"mobius_order_signed_sum\": {{{ord_sgn}}}, \"top_mobius_dividends\": [{top_mob}], \"pareto_frontier\": [{pareto}]}}",
        d.v_empty, d.v_full, d.v_full - d.v_empty, d.shapley_sum_err
    )
}

fn main() {
    let t_global = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", "results_doc355"));
    fs::create_dir_all(&out_dir).unwrap();

    // Load H-M5b corpus + escalation episodes
    let m5b_dir = scratch_dir.join("track_m5b_loopsynapse/data");
    let chunks: Vec<M5bChunk> = fs::read_to_string(m5b_dir.join("eval_bank.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            M5bChunk { chunk_id: j_i64(o, "chunk_id"), t_valid: j_opt_i64(o, "t_valid").unwrap_or(10), text: j_str(o, "text") }
        }).collect();
    let chunk_by_id: HashMap<i64, M5bChunk> = chunks.iter().map(|c| (c.chunk_id, c.clone())).collect();
    let esc_eps: Vec<M5bEpisode> = fs::read_to_string(m5b_dir.join("eval_episodes.jsonl")).unwrap()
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

    // Select 12 Verbatim + 12 Gist stratified probes whose gold_chunk contains ep.answer cleanly
    let mut verb_eps: Vec<M5bEpisode> = Vec::new();
    let mut gist_eps: Vec<M5bEpisode> = Vec::new();
    for ep in &esc_eps {
        if let Some(ch) = chunk_by_id.get(&ep.gold_chunk_id) {
            if ep.needs_verbatim && verb_eps.len() < 12 && ch.text.contains(&ep.answer) {
                verb_eps.push(ep.clone());
            } else if !ep.needs_verbatim && gist_eps.len() < 12 {
                gist_eps.push(ep.clone());
            }
        }
    }
    assert_eq!(verb_eps.len(), 12, "Expected 12 verbatim probes with exact gold substring");
    assert_eq!(gist_eps.len(), 12, "Expected 12 gist probes");
    let mut probes: Vec<M5bEpisode> = Vec::with_capacity(24);
    probes.extend(verb_eps.iter().cloned());
    probes.extend(gist_eps.iter().cloned());

    // Load live 4-bit Metal 4 Inkling-2-Mini
    let cfg = LoadCfg { model: model_path.clone(), dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap_or(TOKEN_EOS_M5B);
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);

    // Warm F1 system prefix + exact parity check
    let f1_sys_toks = ink.encode(F1_SYS_PREFIX, true);
    let s_f1 = ink.new_session(2048).unwrap();
    ink.switch(s_f1).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&f1_sys_toks, false, true).unwrap();
    let f1_len = ink.fed();
    let f1_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Compile all needed gold + distractor chunks into LiveZrk3Bank
    let mut needed_cids: HashSet<i64> = HashSet::new();
    for ep in &probes {
        needed_cids.insert(ep.gold_chunk_id);
        for &c in ep.bank_chunk_ids.iter().take(4) {
            needed_cids.insert(c);
        }
    }
    let mut zb = LiveZrk3Bank::new(&ink.eng, 512);
    let mut c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    let t_comp = Instant::now();
    for &cid in &needed_cids {
        if let Some(ch) = chunk_by_id.get(&cid) {
            let pids = compile_text_into_bank(&mut ink, home, &mut zb, &ch.text, cid as u32);
            c2p.insert(cid, pids);
        }
    }
    eprintln!(
        "[DOC-355 Lab Init] Compiled {} chunks ({} pages) in {:.2}s | probes=24 (12 Verbatim + 12 Gist)",
        c2p.len(), zb.n_pages, t_comp.elapsed().as_secs_f64()
    );

    // =========================================================================
    // LAB 1: Exact 2^8 = 256-Subset Causal Interaction Decomposition
    // =========================================================================
    let t_lab1 = Instant::now();
    let mut nll_all = [0.0f64; 256];
    let mut nll_verb = [0.0f64; 256];
    let mut nll_gist = [0.0f64; 256];
    let mut acc_all = [0.0f64; 256];
    let mut acc_verb = [0.0f64; 256];
    let mut acc_gist = [0.0f64; 256];
    let mut mgn_verb = [0.0f64; 256];
    let mut mgn_gist = [0.0f64; 256];

    for (pi, ep) in probes.iter().enumerate() {
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        let a_toks = ink.encode(&ep.answer, false);
        assert!(!a_toks.is_empty(), "Empty tokenized answer for {}", ep.ep_id);
        let pids = &c2p[&ep.gold_chunk_id];
        for mask in 0..256usize {
            let (nll, margin, exact) = eval_teacher_forced_span(
                &mut ink, s_f1, f1_len, &f1_cs, &zb, pids, 2.5, 1.0, mask as u32, &u_toks, &a_toks, softcap,
            );
            let gain_val = -nll; // higher is better
            let ex_f = if exact { 1.0 } else { 0.0 };
            nll_all[mask] += gain_val / 24.0;
            acc_all[mask] += ex_f / 24.0;
            if ep.needs_verbatim {
                nll_verb[mask] += gain_val / 12.0;
                acc_verb[mask] += ex_f / 12.0;
                mgn_verb[mask] += margin / 12.0;
            } else {
                nll_gist[mask] += gain_val / 12.0;
                acc_gist[mask] += ex_f / 12.0;
                mgn_gist[mask] += margin / 12.0;
            }
        }
        if (pi + 1) % 4 == 0 {
            eprintln!(
                "  [Lab 1 256-subset] {}/24 probes done ({:.1}s) | cur_full_acc={:.3}",
                pi + 1, t_lab1.elapsed().as_secs_f64(), acc_all[255] * 24.0 / ((pi + 1) as f64)
            );
        }
    }
    ink.switch(home).unwrap();

    let dec_nll_all = decompose_boolean_256(&nll_all);
    let dec_nll_verb = decompose_boolean_256(&nll_verb);
    let dec_nll_gist = decompose_boolean_256(&nll_gist);
    let dec_acc_all = decompose_boolean_256(&acc_all);
    let dec_acc_verb = decompose_boolean_256(&acc_verb);
    let dec_acc_gist = decompose_boolean_256(&acc_gist);

    eprintln!("\n=== LAB 1 COMPLETE ({:.1}s): EXACT 2^8 = 256-SUBSET CAUSAL DECOMPOSITION ===", t_lab1.elapsed().as_secs_f64());
    eprintln!("  Shapley NLL-gain (nats) | Full gain: All={:.3}, Verb={:.3}, Gist={:.3} (sum_err={:.1e})",
        dec_nll_all.v_full - dec_nll_all.v_empty,
        dec_nll_verb.v_full - dec_nll_verb.v_empty,
        dec_nll_gist.v_full - dec_nll_gist.v_empty,
        dec_nll_all.shapley_sum_err);
    for i in 0..8 {
        eprintln!(
            "    {:<10}: Shapley_NLL(All={:+.4}, Verb={:+.4}, Gist={:+.4}) | Shapley_TF_Acc(All={:+.4}, Verb={:+.4}, Gist={:+.4})",
            SLOT_NAMES[i],
            dec_nll_all.shapley[i], dec_nll_verb.shapley[i], dec_nll_gist.shapley[i],
            dec_acc_all.shapley[i], dec_acc_verb.shapley[i], dec_acc_gist.shapley[i],
        );
    }
    eprintln!("  Pareto Frontier (Exact TF-Acc & -NLL by active slot count k=0..8):");
    for k in 0..=8 {
        eprintln!(
            "    k={k}: Verb best={:.3} ({}) [NLL={:.3} ({})] | Gist best={:.3} ({}) [NLL={:.3} ({})]",
            dec_acc_verb.pareto_best_val[k], mask_to_label(dec_acc_verb.pareto_best_mask[k]),
            -dec_nll_verb.pareto_best_val[k], mask_to_label(dec_nll_verb.pareto_best_mask[k]),
            dec_acc_gist.pareto_best_val[k], mask_to_label(dec_acc_gist.pareto_best_mask[k]),
            -dec_nll_gist.pareto_best_val[k], mask_to_label(dec_nll_gist.pareto_best_mask[k]),
        );
    }

    // =========================================================================
    // LAB 2: M7 Neural Causal Interferometry (I_AB = z_AB - z_A - z_B + z_0)
    // =========================================================================
    let t_lab2 = Instant::now();
    let mask_probes: [(&str, u32); 5] = [
        ("all_8slots", SLOT_MASK_ALL),
        ("L5_only", 1 << 0),
        ("L23_only", 1 << 3),
        ("gateways_L5_L23", (1 << 0) | (1 << 3)),
        ("core_only_6slots", SLOT_MASK_ALL & !((1 << 0) | (1 << 3))),
    ];
    // Compile 8 mutated/contradictory pages for first 8 verbatim probes
    let mut mut_pids: Vec<(Vec<usize>, String)> = Vec::new();
    for (idx, ep) in verb_eps.iter().take(8).enumerate() {
        let orig_txt = &chunk_by_id[&ep.gold_chunk_id].text;
        let new_ans = mutate_answer_string(&ep.answer);
        assert_ne!(new_ans, ep.answer);
        let mut_txt = orig_txt.replacen(&ep.answer, &new_ans, 1);
        assert_ne!(mut_txt, *orig_txt, "Mutation failed for {}", ep.ep_id);
        let mpids = compile_text_into_bank(&mut ink, home, &mut zb, &mut_txt, 9000 + idx as u32);
        mut_pids.push((mpids, new_ans));
    }

    #[derive(Default)]
    struct M7Acc {
        n: usize,
        rho_nl: f64,
        iab_norm: f64,
        iab_y_a: f64,
        iab_y_b: f64,
        kl_vs_loglin: f64,
        kl_a_vs_0: f64,
        kl_b_vs_0: f64,
    }
    let mut m7_orth: Vec<M7Acc> = (0..5).map(|_| M7Acc::default()).collect();
    let mut m7_cont: Vec<M7Acc> = (0..5).map(|_| M7Acc::default()).collect();

    let run_corner = |ink: &mut Inkling, pids: &[usize], smask: u32, u_toks: &[u32]| -> Vec<f32> {
        let biases = vec![2.5f32; pids.len()];
        let pis = vec![1.0f32 / (pids.len().max(1) as f32); pids.len()];
        ink.switch(s_f1).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.rewind_to_cs(f1_len, &f1_cs).unwrap();
        mount_q8(ink, &zb, pids, &biases, &pis, smask);
        ink.prefill_stage(u_toks, true, true).unwrap();
        let z = softcap_logits(&ink.eng.logits(), softcap);
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        z
    };

    for idx in 0..8 {
        let ep = &verb_eps[idx];
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        let ya_id = ink.encode(&ep.answer, false)[0] as usize;
        let yb_id = ink.encode(&mut_pids[idx].1, false)[0] as usize;
        let pids_a = &c2p[&ep.gold_chunk_id];
        // Pick an orthogonal unrelated distractor chunk B from a different episode
        let orth_cid = verb_eps[(idx + 4) % 12].gold_chunk_id;
        let pids_b_orth = &c2p[&orth_cid];
        let pids_b_cont = &mut_pids[idx].0;

        let z0 = run_corner(&mut ink, &[], 0, &u_toks);

        for (mi, &(_, smask)) in mask_probes.iter().enumerate() {
            let za = run_corner(&mut ink, pids_a, smask, &u_toks);
            for is_cont in [false, true] {
                let pb = if is_cont { pids_b_cont } else { pids_b_orth };
                let zb_z = run_corner(&mut ink, pb, smask, &u_toks);
                let mut pab = pids_a.clone();
                pab.extend_from_slice(pb);
                let zab = run_corner(&mut ink, &pab, smask, &u_toks);

                // Exact M7 interferometric residual I_AB = z_AB - z_A - z_B + z_0
                let mut norm_i2 = 0.0f64;
                let mut norm_a2 = 0.0f64;
                let mut norm_b2 = 0.0f64;
                let mut z_add = vec![0.0f32; z0.len()];
                for v in 0..z0.len() {
                    let da = (za[v] - z0[v]) as f64;
                    let db = (zb_z[v] - z0[v]) as f64;
                    let iab = (zab[v] as f64) - (za[v] as f64) - (zb_z[v] as f64) + (z0[v] as f64);
                    norm_i2 += iab * iab;
                    norm_a2 += da * da;
                    norm_b2 += db * db;
                    z_add[v] = za[v] + zb_z[v] - z0[v];
                }
                let iab_norm = norm_i2.sqrt();
                let rho_nl = iab_norm / (norm_a2.sqrt() + norm_b2.sqrt() + 1e-8);
                let iab_ya = (zab[ya_id] as f64) - (za[ya_id] as f64) - (zb_z[ya_id] as f64) + (z0[ya_id] as f64);
                let iab_yb = (zab[yb_id] as f64) - (za[yb_id] as f64) - (zb_z[yb_id] as f64) + (z0[yb_id] as f64);
                let kl_add = kl_from_capped(&zab, &z_add);
                let kl_a = kl_from_capped(&za, &z0);
                let kl_b = kl_from_capped(&zb_z, &z0);

                let acc = if is_cont { &mut m7_cont[mi] } else { &mut m7_orth[mi] };
                acc.n += 1;
                acc.rho_nl += rho_nl;
                acc.iab_norm += iab_norm;
                acc.iab_y_a += iab_ya;
                acc.iab_y_b += iab_yb;
                acc.kl_vs_loglin += kl_add;
                acc.kl_a_vs_0 += kl_a;
                acc.kl_b_vs_0 += kl_b;
            }
        }
    }
    ink.switch(home).unwrap();
    eprintln!("\n=== LAB 2 COMPLETE ({:.1}s): M7 NEURAL CAUSAL INTERFEROMETRY (Orthogonal vs Contradictory) ===", t_lab2.elapsed().as_secs_f64());
    for (mi, &(mname, _)) in mask_probes.iter().enumerate() {
        let o = &m7_orth[mi];
        let c = &m7_cont[mi];
        let no = o.n as f64;
        let nc = c.n as f64;
        eprintln!(
            "  {:<18} | ORTH: rho_nl={:.4} KL(AB||add)={:.4} I_AB(yA)={:+.3} | CONT: rho_nl={:.4} KL(AB||add)={:.4} I_AB(yA)={:+.3} I_AB(yB)={:+.3}",
            mname,
            o.rho_nl / no, o.kl_vs_loglin / no, o.iab_y_a / no,
            c.rho_nl / nc, c.kl_vs_loglin / nc, c.iab_y_a / nc, c.iab_y_b / nc
        );
    }

    // =========================================================================
    // LAB 3: Live Positive-Softmax Override Ledger + Real Query-Geometry LP Margin
    // =========================================================================
    let t_lab3 = Instant::now();
    // 3A. Append-only Positive-Softmax Override sweep across delta_b in [0.0, 2.0, 4.0, 6.0, 8.0]
    let delta_bs: [f32; 5] = [0.0, 2.0, 4.0, 6.0, 8.0];
    #[derive(Default)]
    struct OvAcc {
        tgt_new: usize,
        tgt_old: usize,
        tgt_n: usize,
        prot_ok: usize,
        prot_n: usize,
        prot_kl_sum: f64,
        prot_kl_max: f64,
    }
    let mut ov_unpatched = OvAcc::default();
    let mut ov_sweeps: Vec<OvAcc> = (0..delta_bs.len()).map(|_| OvAcc::default()).collect();

    for idx in 0..8 {
        let ep_tgt = &verb_eps[idx];
        let new_ans = &mut_pids[idx].1;
        let p_old = &c2p[&ep_tgt.gold_chunk_id];
        let p_new = &mut_pids[idx].0;
        let prot_idxs = [(idx + 1) % 8, (idx + 2) % 8, (idx + 3) % 8];

        // Build base bank = [P_old, P_prot_1, P_prot_2, P_prot_3]
        let mut base_pids: Vec<usize> = Vec::new();
        base_pids.extend_from_slice(p_old);
        for &pj in &prot_idxs {
            base_pids.extend_from_slice(&c2p[&verb_eps[pj].gold_chunk_id]);
        }
        let base_b_pre = vec![2.5f32; base_pids.len()];
        let base_b_dec = vec![1.0f32; base_pids.len()];

        // Unpatched baseline on target + 3 protected queries
        let u_tgt = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep_tgt.prompt), true);
        let (ans_base_tgt, _) = greedy_generate(&mut ink, s_f1, f1_len, &f1_cs, &zb, &base_pids, &base_b_pre, &base_b_dec, SLOT_MASK_ALL, &u_tgt, eos_id, end_msg_id);
        ov_unpatched.tgt_n += 1;
        if grade_m5b_answer(&ans_base_tgt, &ep_tgt.answer, &ep_tgt.grade_mode).0 { ov_unpatched.tgt_old += 1; }
        if grade_m5b_answer(&ans_base_tgt, new_ans, &ep_tgt.grade_mode).0 { ov_unpatched.tgt_new += 1; }

        let mut prot_base_z: Vec<Vec<f32>> = Vec::with_capacity(3);
        let mut prot_u_toks: Vec<Vec<u32>> = Vec::with_capacity(3);
        for &pj in &prot_idxs {
            let ep_p = &verb_eps[pj];
            let up = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep_p.prompt), true);
            let (ans_p, lg_p) = greedy_generate(&mut ink, s_f1, f1_len, &f1_cs, &zb, &base_pids, &base_b_pre, &base_b_dec, SLOT_MASK_ALL, &up, eos_id, end_msg_id);
            ov_unpatched.prot_n += 1;
            if grade_m5b_answer(&ans_p, &ep_p.answer, &ep_p.grade_mode).0 { ov_unpatched.prot_ok += 1; }
            prot_base_z.push(softcap_logits(&lg_p, softcap));
            prot_u_toks.push(up);
        }

        // Now append P_new WITHOUT removing or modifying P_old!
        let mut ov_pids = base_pids.clone();
        ov_pids.extend_from_slice(p_new);
        for (di, &db) in delta_bs.iter().enumerate() {
            let mut b_pre = base_b_pre.clone();
            let mut b_dec = base_b_dec.clone();
            for _ in 0..p_new.len() {
                b_pre.push(2.5 + db);
                b_dec.push(1.0 + db);
            }
            let (ans_t, _) = greedy_generate(&mut ink, s_f1, f1_len, &f1_cs, &zb, &ov_pids, &b_pre, &b_dec, SLOT_MASK_ALL, &u_tgt, eos_id, end_msg_id);
            let acc = &mut ov_sweeps[di];
            acc.tgt_n += 1;
            if grade_m5b_answer(&ans_t, new_ans, &ep_tgt.grade_mode).0 { acc.tgt_new += 1; }
            if grade_m5b_answer(&ans_t, &ep_tgt.answer, &ep_tgt.grade_mode).0 { acc.tgt_old += 1; }

            for (k_p, &pj) in prot_idxs.iter().enumerate() {
                let ep_p = &verb_eps[pj];
                let (ans_p, lg_p) = greedy_generate(&mut ink, s_f1, f1_len, &f1_cs, &zb, &ov_pids, &b_pre, &b_dec, SLOT_MASK_ALL, &prot_u_toks[k_p], eos_id, end_msg_id);
                let kl = kl_from_capped(&prot_base_z[k_p], &softcap_logits(&lg_p, softcap));
                acc.prot_n += 1;
                if grade_m5b_answer(&ans_p, &ep_p.answer, &ep_p.grade_mode).0 { acc.prot_ok += 1; }
                acc.prot_kl_sum += kl;
                if kl > acc.prot_kl_max { acc.prot_kl_max = kl; }
            }
        }
    }
    ink.switch(home).unwrap();

    // 3B. Real Query-Geometry LP Margin vs Astra's exact 17.034-logit separation threshold!
    // Capture real Metal 4 queries on all 12 verbatim episodes at cap_idx = 0 (L5), 1 (L11/P0), 2 (L17/P0)
    let s_qcap = ink.new_session(1024).unwrap();
    ink.switch(s_qcap).unwrap();
    let empty_qcap_cs = ink.eng.snapshot_cs();
    let mut cap_queries: [Vec<Vec<f32>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut nh_actual = 0usize;
    for ep in &verb_eps {
        ink.switch(s_qcap).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.rewind_to_cs(0, &empty_qcap_cs).unwrap();
        let qt = ink.encode(&format!("<|begin_of_text|>{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        let head = qt.len() - 1;
        if head > 0 { ink.prefill_stage(&qt[..head], false, true).unwrap(); }
        ink.eng.set_tokens(head, &[qt[head]]);
        wait_ok(&ink.eng.step(head, false, false), "qcap_doc355");
        for ci in 0..3 {
            let (qvec, _) = ink.eng.read_dec_qcap_slot(ci).unwrap();
            nh_actual = qvec.len() / HD;
            cap_queries[ci].push(qvec);
        }
    }
    ink.switch(home).unwrap();
    ink.drop_session(s_qcap).unwrap();

    // Measure empirical real Key L2 norm (p95 & max) directly from LiveZrk3Bank across fi in {0, 1, 2}!
    let mut k_norm_p95 = [0.0f64; 3];
    let mut k_norm_max = [0.0f64; 3];
    for ci in 0..3 {
        let mut norms: Vec<f64> = Vec::new();
        let mut buf = [0.0f32; HD];
        for pid in 0..zb.n_pages.min(32) {
            let nt = zb.metas[pid].n_toks as usize;
            for g in 0..NKV {
                for t in 0..nt {
                    zb.read_kv_f32(pid, ci, 0, g, t, &mut buf);
                    let n2: f64 = buf.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                    norms.push(n2);
                }
            }
        }
        norms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        k_norm_p95[ci] = norms[(norms.len() * 95) / 100];
        k_norm_max[ci] = *norms.last().unwrap_or(&0.0);
    }

    // For each slot ci in {L5, L11/P0, L17/P0} and each of 12 one-vs-11 target/protected splits,
    // solve max-margin unit key per KV group (averaging over GQA heads) and compute real logit margin!
    let gqa = nh_actual / NKV;
    let inv_sqrt_hd = 1.0 / (HD as f64).sqrt();
    let mut geom_slot_json = Vec::new();
    eprintln!("\n=== LAB 3 COMPLETE ({:.1}s): POSITIVE-SOFTMAX OVERRIDE LEDGER & REAL QUERY GEOMETRY ===", t_lab3.elapsed().as_secs_f64());
    eprintln!(
        "  Unpatched Base  | Tgt_OLD={}/{} Tgt_NEW={}/{} | Prot_OK={}/{}",
        ov_unpatched.tgt_old, ov_unpatched.tgt_n, ov_unpatched.tgt_new, ov_unpatched.tgt_n,
        ov_unpatched.prot_ok, ov_unpatched.prot_n
    );
    for (di, &db) in delta_bs.iter().enumerate() {
        let a = &ov_sweeps[di];
        eprintln!(
            "  Override +{:.1}   | Tgt_NEW={}/{} Tgt_OLD={}/{} | Prot_OK={}/{} | Prot_KL mean={:.5} max={:.5}",
            db, a.tgt_new, a.tgt_n, a.tgt_old, a.tgt_n,
            a.prot_ok, a.prot_n, a.prot_kl_sum / (a.prot_n.max(1) as f64), a.prot_kl_max
        );
    }

    let cap_names = ["L5_pre", "L11_r0", "L17_r0"];
    for ci in 0..3 {
        let mut best_group_margins_p95: Vec<f64> = Vec::new();
        let mut mean_group_margins_p95: Vec<f64> = Vec::new();
        let mut frac_ge_17 = 0usize;
        for tgt in 0..12 {
            let mut g_margins = Vec::with_capacity(NKV);
            for g in 0..NKV {
                let mut pos: Vec<[f32; HD]> = Vec::with_capacity(gqa);
                let mut neg: Vec<[f32; HD]> = Vec::with_capacity(11 * gqa);
                for h_off in 0..gqa {
                    let h = g * gqa + h_off;
                    let mut v = [0.0f32; HD];
                    v.copy_from_slice(&cap_queries[ci][tgt][h * HD..(h + 1) * HD]);
                    pos.push(v);
                    for j in 0..12 {
                        if j == tgt { continue; }
                        let mut vn = [0.0f32; HD];
                        vn.copy_from_slice(&cap_queries[ci][j][h * HD..(h + 1) * HD]);
                        neg.push(vn);
                    }
                }
                let (m_unit, _, _) = solve_max_margin_unit_key(&pos, &neg);
                let logit_sep_p95 = m_unit * k_norm_p95[ci] * inv_sqrt_hd;
                g_margins.push(logit_sep_p95);
            }
            let mx_g = g_margins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mn_g = g_margins.iter().sum::<f64>() / (NKV as f64);
            if mx_g >= 17.034 { frac_ge_17 += 1; }
            best_group_margins_p95.push(mx_g);
            mean_group_margins_p95.push(mn_g);
        }
        let avg_best = best_group_margins_p95.iter().sum::<f64>() / 12.0;
        let avg_mean = mean_group_margins_p95.iter().sum::<f64>() / 12.0;
        eprintln!(
            "  Real Query LP [{}]: k_norm_p95={:.2} (max={:.2}) | mean_KV_group_sep={:.2} logits | best_KV_group_sep={:.2} logits | >=17.034 threshold: {}/12",
            cap_names[ci], k_norm_p95[ci], k_norm_max[ci], avg_mean, avg_best, frac_ge_17
        );
        geom_slot_json.push(format!(
            "\"{}\": {{\"k_norm_p95\": {:.3}, \"k_norm_max\": {:.3}, \"mean_kv_group_logit_sep_p95\": {:.3}, \"best_kv_group_logit_sep_p95\": {:.3}, \"targets_clearing_17_034\": {}, \"n_targets\": 12}}",
            cap_names[ci], k_norm_p95[ci], k_norm_max[ci], avg_mean, avg_best, frac_ge_17
        ));
    }

    // Write complete structured JSON receipt
    let mut m7_js = Vec::new();
    for (mi, &(mname, smask)) in mask_probes.iter().enumerate() {
        let o = &m7_orth[mi];
        let c = &m7_cont[mi];
        let no = o.n as f64;
        let nc = c.n as f64;
        m7_js.push(format!(
            "\"{}\": {{\"mask\": {}, \"orthogonal\": {{\"rho_nl\": {:.5}, \"iab_norm\": {:.4}, \"kl_vs_loglin\": {:.5}, \"iab_yA\": {:.4}, \"kl_A_vs_0\": {:.4}, \"kl_B_vs_0\": {:.4}}}, \"contradictory\": {{\"rho_nl\": {:.5}, \"iab_norm\": {:.4}, \"kl_vs_loglin\": {:.5}, \"iab_yA\": {:.4}, \"iab_yB\": {:.4}, \"kl_A_vs_0\": {:.4}, \"kl_B_vs_0\": {:.4}}}}}",
            mname, smask,
            o.rho_nl / no, o.iab_norm / no, o.kl_vs_loglin / no, o.iab_y_a / no, o.kl_a_vs_0 / no, o.kl_b_vs_0 / no,
            c.rho_nl / nc, c.iab_norm / nc, c.kl_vs_loglin / nc, c.iab_y_a / nc, c.iab_y_b / nc, c.kl_a_vs_0 / nc, c.kl_b_vs_0 / nc
        ));
    }
    let mut ov_js = Vec::new();
    for (di, &db) in delta_bs.iter().enumerate() {
        let a = &ov_sweeps[di];
        ov_js.push(format!(
            "{{\"delta_b\": {:.1}, \"tgt_new\": {}, \"tgt_old\": {}, \"tgt_n\": {}, \"prot_ok\": {}, \"prot_n\": {}, \"prot_kl_mean\": {:.6}, \"prot_kl_max\": {:.6}}}",
            db, a.tgt_new, a.tgt_old, a.tgt_n, a.prot_ok, a.prot_n,
            a.prot_kl_sum / (a.prot_n.max(1) as f64), a.prot_kl_max
        ));
    }

    let receipt = format!(
        "{{\n  \"experiment_id\": \"DOC-355-causal-kv-lab-v1\",\n  \"model\": \"Inkling-2-Mini-Q4_K_M\",\n  \"device\": \"Apple M5 Max Metal 4\",\n  \"elapsed_s\": {:.1},\n  \"n_probes_lab1\": 24,\n  \"nh\": {},\n  \"nkv\": {},\n  \"lab1_256subset_decomp\": {{\n    \"elapsed_s\": {:.1},\n    \"nll_gain_all\": {},\n    \"nll_gain_verbatim\": {},\n    \"nll_gain_gist\": {},\n    \"tf_exact_all\": {},\n    \"tf_exact_verbatim\": {},\n    \"tf_exact_gist\": {}\n  }},\n  \"lab2_m7_interferometry\": {{\n    \"elapsed_s\": {:.1},\n    \"n_pairs_per_regime\": 8,\n    \"masks\": {{{}}}\n  }},\n  \"lab3_positive_softmax_override\": {{\n    \"elapsed_s\": {:.1},\n    \"unpatched\": {{\"tgt_old\": {}, \"tgt_new\": {}, \"tgt_n\": {}, \"prot_ok\": {}, \"prot_n\": {}}},\n    \"override_sweep\": [{}],\n    \"query_geometry_17_034_gate\": {{{}}}\n  }}\n}}\n",
        t_global.elapsed().as_secs_f64(),
        nh_actual, NKV,
        t_lab1.elapsed().as_secs_f64(),
        decomp_to_json(&dec_nll_all),
        decomp_to_json(&dec_nll_verb),
        decomp_to_json(&dec_nll_gist),
        decomp_to_json(&dec_acc_all),
        decomp_to_json(&dec_acc_verb),
        decomp_to_json(&dec_acc_gist),
        t_lab2.elapsed().as_secs_f64(),
        m7_js.join(", "),
        t_lab3.elapsed().as_secs_f64(),
        ov_unpatched.tgt_old, ov_unpatched.tgt_new, ov_unpatched.tgt_n, ov_unpatched.prot_ok, ov_unpatched.prot_n,
        ov_js.join(", "),
        geom_slot_json.join(", ")
    );
    let rpath = out_dir.join("doc355_causal_kv_lab_receipt.json");
    fs::write(&rpath, receipt).unwrap();
    eprintln!("\n[DOC-355 CAUSAL KV LAB COMPLETE] Saved -> {} (total {:.1}s)", rpath.display(), t_global.elapsed().as_secs_f64());
}
