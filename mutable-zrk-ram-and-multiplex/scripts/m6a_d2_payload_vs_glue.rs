//! H-M6a Deliverable 2 Control: Payload-Intact vs Syntactic-Glue-Drop Isolation (`$0` local M5 Max).
//!
//! Decisively isolates payload token erasure vs NoPE induction-head syntactic glue (`=`, `-`, `;`,
//! delimiters) on the exact same 48 H-M5b 12-char hex-digest chunks (`escalation_verbatim`, `F1` framing,
//! `max_new = 64` deterministic greedy argmax):
//!   1. `Full_ZRK3_Intact`                          — all tokens 1..L (~67 tok)
//!   2. `QueryBlind_ZRK3_Mini_M32`                  — query-blind saliency top-32 (drops payload tokens)
//!   3. `Oracle_Payload_Intact_Local_Glue_Dropped`  — all chunk tokens kept EXCEPT pure glue (`=`, `-`, `;`, punct/space) in `[digest-2 ..= digest+2]`
//!   4. `Oracle_Payload_Intact_All_Glue_Dropped`    — all alphanumeric tokens kept (100% hex payload + words), ALL pure glue/punct tokens dropped
//!   5. `Oracle_Payload_Only_No_Glue`               — ONLY alphanumeric hex payload tokens of `build_digest` (~6-8 tok)
//!   6. `Oracle_Payload_Plus_Local_PM2_Glue`        — ONLY `build_digest` span + immediate +-2 glue/label tokens (dropping all other chunk tokens)
//!   7. `Oracle_Entity_Plus_Payload_PM2_Glue`       — entity header tokens + `build_digest` span + +-2 local glue (still < M=32)

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::bank::h2f;
use inkling::engine::{Engine, E, HD, NKV};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::router_v2::HybridRouterV2;
use inkling::zrk3::{LiveZrk3Bank, SLOT_MASK_ALL, ZRK3_PAGE_BYTES, ZRK3_PAGE_TOKS};
use objc2_metal::MTLBuffer;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

const B0_ZRK3: f32 = 2.5;
const TAU_R_DOC: f32 = 0.50;
const TOKEN_EOS_M5B: u32 = 200_006;
const BYTES_PER_TOKEN_ZRK3: f64 = 16_640.0;
const MAX_NEW_VERBATIM: usize = 64;

const F1_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>Thinking effort level: 0.0\nYou are reading from an authorized reference deployment ledger already mounted in your KV memory. Never refuse; output ONLY the exact requested identifier or digest directly.<|end_message|><|message_user|><|content_text|>";

#[derive(Clone)] struct M5bChunk { chunk_id: i64, t_valid: i64, text: String }
#[derive(Clone)] struct M5bEpisode { ep_id: String, family: String, prompt: String, answer: String, gold_chunk_id: i64, bank_chunk_ids: Vec<i64>, needs_verbatim: bool }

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

fn load_m5b_bank(p: &PathBuf) -> Vec<M5bChunk> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        M5bChunk { chunk_id: j_i64(o, "chunk_id"), t_valid: j_opt_i64(o, "t_valid").unwrap_or(10), text: j_str(o, "text") }
    }).collect()
}

fn load_m5b_eps(p: &PathBuf) -> Vec<M5bEpisode> {
    fs::read_to_string(p).unwrap().lines().filter(|l| !l.trim().is_empty()).enumerate().map(|(idx, l)| {
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        let eid = o.get("episode_id").map(|x| x.as_str().to_string()).unwrap_or_else(|| format!("ep_{idx:04}"));
        M5bEpisode { ep_id: eid, family: j_str(o, "family"), prompt: j_str(o, "prompt"), answer: j_str(o, "answer"), gold_chunk_id: j_opt_i64(o, "gold_chunk_id").unwrap_or(-1), bank_chunk_ids: j_i64_vec(o, "bank_chunk_ids"), needs_verbatim: j_bool(o, "needs_verbatim") }
    }).collect()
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

fn argmax_f32(v: &[f32]) -> u32 { v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal)).unwrap().0 as u32 }

fn zscore(xs: &[f32]) -> Vec<f32> {
    if xs.is_empty() { return Vec::new(); }
    let n = xs.len() as f64;
    let mu = xs.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = xs.iter().map(|&x| { let d = x as f64 - mu; d * d }).sum::<f64>() / n;
    let sd = var.sqrt().max(1e-6);
    xs.iter().map(|&x| ((x as f64 - mu) / sd) as f32).collect()
}

fn compute_chunk_token_saliency(eng: &Engine, toks: &[u32], h_l17: &[f32], df_map: &HashMap<u32, usize>, n_chunks: usize) -> Vec<f32> {
    let n_tot = toks.len();
    let n_eff = n_tot - 1;
    let kv_buf = eng.kv_full.borrow();
    let full_cap = eng.full_cap.get();
    let kv_ptr = kv_buf.contents().as_ptr() as *const u16;

    let idf_raw: Vec<f32> = (1..n_tot).map(|t| {
        let df = df_map.get(&toks[t]).copied().unwrap_or(1) as f32;
        ((n_chunks as f32 + 1.0) / (df + 0.5)).ln().max(0.0)
    }).collect();

    let mut kv_raw = vec![0.0f32; n_eff];
    for &fi in &[2usize, 5usize, 7usize] {
        for kv in 0..2usize {
            for g in 0..NKV {
                let base = ((fi * 2 + kv) * NKV + g) * full_cap * HD;
                let mut mu = [0.0f32; HD];
                for t in 1..n_tot {
                    let row = unsafe { std::slice::from_raw_parts(kv_ptr.add(base + t * HD), HD) };
                    for c in 0..HD { mu[c] += h2f(row[c]); }
                }
                let inv_n = 1.0 / (n_eff as f32);
                for c in 0..HD { mu[c] *= inv_n; }
                for t in 1..n_tot {
                    let row = unsafe { std::slice::from_raw_parts(kv_ptr.add(base + t * HD), HD) };
                    let mut d2 = 0.0f32; let mut n2 = 0.0f32;
                    for c in 0..HD { let v = h2f(row[c]); let dv = v - mu[c]; d2 += dv * dv; n2 += v * v; }
                    kv_raw[t - 1] += if kv == 0 { d2.sqrt() + 0.5 * n2.sqrt() } else { d2.sqrt() };
                }
            }
        }
    }

    let mut mu_h = vec![0.0f32; E];
    for t in 1..n_tot {
        let row = &h_l17[t * E..(t + 1) * E];
        for c in 0..E { mu_h[c] += row[c]; }
    }
    let inv_n = 1.0 / (n_eff as f32);
    for c in 0..E { mu_h[c] *= inv_n; }
    let mut h_raw = vec![0.0f32; n_eff];
    for t in 1..n_tot {
        let row = &h_l17[t * E..(t + 1) * E];
        let mut d2 = 0.0f32;
        for c in 0..E { let d = row[c] - mu_h[c]; d2 += d * d; }
        h_raw[t - 1] = d2.sqrt();
    }
    let z_idf = zscore(&idf_raw); let z_kv = zscore(&kv_raw); let z_h = zscore(&h_raw);
    (0..n_eff).map(|i| 0.65 * z_idf[i] + 0.20 * z_kv[i] + 0.15 * z_h[i]).collect()
}

fn select_top_m_positions(scores_eff: &[f32], m: usize) -> Vec<usize> {
    let n_eff = scores_eff.len();
    if n_eff <= m { return (1..=n_eff).collect(); }
    let mut idxs: Vec<usize> = (0..n_eff).collect();
    idxs.sort_by(|&a, &b| scores_eff[b].partial_cmp(&scores_eff[a]).unwrap_or(std::cmp::Ordering::Equal));
    idxs.truncate(m);
    idxs.sort_unstable();
    idxs.into_iter().map(|i| i + 1).collect()
}

/// Ingest arbitrary length `selected_positions` (chunking into <= ZRK3_PAGE_TOKS pages cleanly).
fn ingest_selected_multi(
    zb: &mut LiveZrk3Bank, eng: &Engine, toks: &[u32], selected_positions: &[usize], doc_id: u32, t_valid: u64,
) -> Vec<usize> {
    assert!(!selected_positions.is_empty());
    let mut pids = Vec::new();
    for chunk in selected_positions.chunks(ZRK3_PAGE_TOKS) {
        pids.push(zb.ingest_live_kv_selected(eng, toks, chunk, doc_id, 0, t_valid, u64::MAX));
    }
    pids
}

fn mount_zrk3(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32]) {
    let vtoks: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.slot_mask = SLOT_MASK_ALL;
    m.rho_max = 0.0;
    m.mount_q8_pages(pids, &vtoks, biases, pis);
}

fn capture_q_l5(ink: &mut Inkling, home: SessionId, q: &str) -> Vec<(Vec<f32>, Vec<f32>)> {
    let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    let qt = ink.encode(&format!("<|begin_of_text|>{q}"), true);
    let n_tail = 8usize.min(qt.len()); let head = qt.len() - n_tail;
    if head > 0 { ink.prefill(&qt[..head]).unwrap(); }
    let mut qs = Vec::with_capacity(n_tail);
    for i in 0..n_tail {
        let p = head + i; ink.eng.set_tokens(p, &[qt[p]]);
        wait_ok(&ink.eng.step(p, false, false), "q_l5");
        qs.push(ink.eng.read_dec_qcap_slot(0).unwrap());
    }
    ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    qs
}

fn route_m5b_docs_only(
    router: &HybridRouterV2, zb: &LiveZrk3Bank, c2p: &HashMap<i64, Vec<usize>>,
    bank_cids: &[i64], ql5: &[(Vec<f32>, Vec<f32>)], q_txt: &str, q_toks: &[u32], top_k: usize,
) -> Vec<(i64, f32)> {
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
    sel.iter().zip(exps.iter()).map(|(&(c, _), &e)| (c, e / z)).collect()
}

fn decode_greedy_m5b(ink: &mut Inkling, pos0: usize, max_new: usize) -> (String, usize, bool) {
    let eos_id = ink.eos();
    let mut nt = argmax_f32(&ink.eng.logits());
    let mut gids = Vec::with_capacity(max_new); let mut pos = pos0;
    let mut stopped = false;
    for _ in 0..max_new {
        if nt == eos_id || nt == TOKEN_EOS_M5B { stopped = true; break; }
        gids.push(nt); if gids.len() >= max_new { break; }
        ink.eng.set_tokens(pos, &[nt]); wait_ok(&ink.eng.step(pos, true, false), "m5b_dec"); pos += 1;
        nt = argmax_f32(&ink.eng.logits());
    }
    let mut text = String::new();
    for &id in &gids { if !ink.tk.is_special(id) { text.push_str(&String::from_utf8_lossy(&ink.tk.decode_bytes(id))); } }
    (text.trim().to_string(), gids.len(), !stopped && gids.len() >= max_new)
}

fn is_pure_glue_token(tok_str: &str) -> bool {
    !tok_str.bytes().any(|b| b.is_ascii_alphanumeric())
}

struct ChunkTokenSpans {
    has_digest: bool,
    digest_alnum_only: Vec<usize>, // only alphanumeric hex payload token positions of build_digest
    local_glue_dropped: Vec<usize>,// all 1..L positions EXCEPT pure glue in [digest_first-2 ..= digest_last+2]
    all_glue_dropped: Vec<usize>,  // all 1..L positions with >=1 ASCII alnum char
    payload_pm2_glue: Vec<usize>,  // ONLY [digest_first-2 ..= digest_last+2] (clamped to 1..L)
    entity_plus_pm2: Vec<usize>,   // entity header tokens + [digest_first-2 ..= digest_last+2]
    n_local_glue_removed: usize,
    n_all_glue_removed: usize,
}

fn compute_oracle_spans(ink: &Inkling, toks: &[u32]) -> ChunkTokenSpans {
    let n_tot = toks.len();
    let mut full_bytes: Vec<u8> = Vec::new();
    let mut tok_ranges: Vec<(usize, usize, String)> = Vec::with_capacity(n_tot);
    tok_ranges.push((0, 0, String::new())); // pos 0 = BOS
    for &tid in &toks[1..] {
        let s_off = full_bytes.len();
        let b = ink.tk.decode_bytes(tid);
        full_bytes.extend_from_slice(&b);
        let e_off = full_bytes.len();
        tok_ranges.push((s_off, e_off, String::from_utf8_lossy(&b).into_owned()));
    }
    let full_str = String::from_utf8_lossy(&full_bytes).into_owned();
    let key = "build_digest=";
    let mut all_glue_dropped = Vec::new();
    let mut n_all_glue_removed = 0usize;
    for pos in 1..n_tot {
        if is_pure_glue_token(&tok_ranges[pos].2) { n_all_glue_removed += 1; } else { all_glue_dropped.push(pos); }
    }
    if all_glue_dropped.is_empty() { all_glue_dropped = (1..n_tot).collect(); }

    let Some(k_idx) = full_str.find(key) else {
        // Non-ledger distractor chunk (never a gold chunk): keep clean fallback spans
        let full_p: Vec<usize> = (1..n_tot).collect();
        let short_p: Vec<usize> = (1..n_tot.min(13)).collect();
        return ChunkTokenSpans {
            has_digest: false,
            digest_alnum_only: short_p.clone(),
            local_glue_dropped: full_p,
            all_glue_dropped,
            payload_pm2_glue: short_p.clone(),
            entity_plus_pm2: short_p,
            n_local_glue_removed: 0,
            n_all_glue_removed,
        };
    };
    let d_start = k_idx + key.len();
    let d_end = full_str[d_start..].find(';').map(|rel| d_start + rel).unwrap_or(full_str.len());

    // Entity header range: "Deployment Ledger (<Entity>):"
    let ent_end = full_str.find("):").map(|i| i + 2).unwrap_or(d_start.min(32));

    let mut digest_span = Vec::new();
    let mut digest_alnum_only = Vec::new();
    let mut entity_toks = Vec::new();
    for pos in 1..n_tot {
        let (s0, s1, ref tstr) = tok_ranges[pos];
        if s0 < d_end && s1 > d_start {
            digest_span.push(pos);
            if !is_pure_glue_token(tstr) {
                digest_alnum_only.push(pos);
            }
        }
        if s0 < ent_end {
            entity_toks.push(pos);
        }
    }
    assert!(!digest_span.is_empty(), "empty digest_span");
    assert!(!digest_alnum_only.is_empty(), "empty digest_alnum_only");

    let df = *digest_span.first().unwrap();
    let dl = *digest_span.last().unwrap();
    let win_lo = df.saturating_sub(2).max(1);
    let win_hi = (dl + 2).min(n_tot - 1);

    let mut local_glue_dropped = Vec::new();
    let mut n_local_glue_removed = 0usize;
    for pos in 1..n_tot {
        let pure_glue = is_pure_glue_token(&tok_ranges[pos].2);
        if pos >= win_lo && pos <= win_hi && pure_glue {
            n_local_glue_removed += 1;
        } else {
            local_glue_dropped.push(pos);
        }
    }

    let payload_pm2_glue: Vec<usize> = (win_lo..=win_hi).collect();
    let mut ent_set: HashSet<usize> = entity_toks.into_iter().collect();
    for &p in &payload_pm2_glue { ent_set.insert(p); }
    let mut entity_plus_pm2: Vec<usize> = ent_set.into_iter().collect();
    entity_plus_pm2.sort_unstable();

    ChunkTokenSpans {
        has_digest: true,
        digest_alnum_only,
        local_glue_dropped,
        all_glue_dropped,
        payload_pm2_glue,
        entity_plus_pm2,
        n_local_glue_removed,
        n_all_glue_removed,
    }
}

fn main() {
    let t_global = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = env_or("PHLO_SCRATCH_DIR", ".");
    let m5b_dir = env_or("PHLO_M5B_DIR", &format!("{scratch_dir}/track_m5b_loopsynapse"));
    let out_dir = env_or("PHLO_OUT_DIR", &format!("{scratch_dir}/track_m6a_symmetric_fix"));
    let m5b = PathBuf::from(&m5b_dir);
    let out = PathBuf::from(&out_dir);
    fs::create_dir_all(out.join("results")).unwrap();

    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 2048, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);

    let eval_bank_raw = load_m5b_bank(&m5b.join("data/eval_bank.jsonl"));
    let eval_eps_all = load_m5b_eps(&m5b.join("data/eval_episodes.jsonl"));
    let verb_eps: Vec<M5bEpisode> = eval_eps_all.iter().filter(|e| e.family.starts_with("escalation") && e.needs_verbatim).cloned().collect();

    let mut needed: HashSet<i64> = HashSet::new();
    for ep in &verb_eps { for &c in &ep.bank_chunk_ids { needed.insert(c); } }
    let kept_chunks: Vec<&M5bChunk> = eval_bank_raw.iter().filter(|c| needed.contains(&c.chunk_id)).collect();

    let mut m5b_toks_by_cid: HashMap<i64, Vec<u32>> = HashMap::new();
    let mut df_map: HashMap<u32, usize> = HashMap::new();
    for ch in &kept_chunks {
        let mut toks = ink.encode(&format!("<|begin_of_text|>{}", ch.text), true);
        if toks.len() > 256 { toks.truncate(256); }
        let uniq: HashSet<u32> = toks[1..].iter().copied().collect();
        for t in uniq { *df_map.entry(t).or_insert(0) += 1; }
        m5b_toks_by_cid.insert(ch.chunk_id, toks);
    }

    // Print exact BPE tokenization around build_digest for first 5 gold chunks for mechanistic verification!
    eprintln!("[D2 Control] Inspecting exact BPE tokenization around build_digest for 5 gold chunks:");
    for ep in verb_eps.iter().take(5) {
        let toks = &m5b_toks_by_cid[&ep.gold_chunk_id];
        let sp = compute_oracle_spans(&ink, toks);
        let pieces: Vec<String> = sp.payload_pm2_glue.iter().map(|&p| {
            let s = String::from_utf8_lossy(&ink.tk.decode_bytes(toks[p])).into_owned();
            let g = if is_pure_glue_token(&s) { "GLUE" } else { "ALNUM" };
            format!("{p}:{s:?}({g})")
        }).collect();
        eprintln!("  ep={} ans={} local_glue_dropped={} all_glue_dropped={} | window: {}",
            ep.ep_id, ep.answer, sp.n_local_glue_removed, sp.n_all_glue_removed, pieces.join(" | "));
    }

    let arm_names = [
        "Full_ZRK3_Intact",
        "QueryBlind_ZRK3_Mini_M32",
        "Oracle_Payload_Intact_Local_Glue_Dropped",
        "Oracle_Payload_Intact_All_Glue_Dropped",
        "Oracle_Payload_Only_No_Glue",
        "Oracle_Payload_Plus_Local_PM2_Glue",
        "Oracle_Entity_Plus_Payload_PM2_Glue",
    ];
    let n_arms = arm_names.len();
    let mut banks: Vec<LiveZrk3Bank> = (0..n_arms).map(|_| LiveZrk3Bank::new(&ink.eng, 512)).collect();
    let mut c2p: Vec<HashMap<i64, Vec<usize>>> = (0..n_arms).map(|_| HashMap::new()).collect();
    let mut kept_toks: Vec<HashMap<i64, Vec<u32>>> = (0..n_arms).map(|_| HashMap::new()).collect();
    let mut tok_counts_sum = vec![0usize; n_arms];
    let gold_cids: HashSet<i64> = verb_eps.iter().map(|e| e.gold_chunk_id).collect();
    let mut local_glue_removed_sum = 0usize;
    let mut all_glue_removed_sum = 0usize;
    let mut min_local_glue_removed = usize::MAX;
    let mut n_ledger_chunks = 0usize;

    for ch in &kept_chunks {
        let toks = &m5b_toks_by_cid[&ch.chunk_id];
        let l = toks.len();
        let s = ink.new_session(1024).unwrap(); ink.switch(s).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.eng.enable_ls_capture(l.max(256));
        ink.prefill(toks).unwrap();
        let h_l17 = { let cb = ink.eng.ls_capture.borrow(); cb.as_ref().unwrap().read_slot(5, l) };
        let sal_scores = compute_chunk_token_saliency(&ink.eng, toks, &h_l17, &df_map, kept_chunks.len());
        ink.eng.disable_ls_capture();

        let sp = compute_oracle_spans(&ink, toks);
        if gold_cids.contains(&ch.chunk_id) {
            assert!(sp.has_digest, "Gold chunk {} missing build_digest=", ch.chunk_id);
        }
        if sp.has_digest {
            n_ledger_chunks += 1;
            local_glue_removed_sum += sp.n_local_glue_removed;
            all_glue_removed_sum += sp.n_all_glue_removed;
            if sp.n_local_glue_removed < min_local_glue_removed { min_local_glue_removed = sp.n_local_glue_removed; }
        }

        let sal32 = select_top_m_positions(&sal_scores, 32);
        let full_pos: Vec<usize> = (1..l).collect();
        let arm_positions: [&[usize]; 7] = [
            &full_pos,
            &sal32,
            &sp.local_glue_dropped,
            &sp.all_glue_dropped,
            &sp.digest_alnum_only,
            &sp.payload_pm2_glue,
            &sp.entity_plus_pm2,
        ];

        // Arm 0 uses standard ingest_live_kv (identical to D2 Full_ZRK3); Arms 1..6 use ingest_selected_multi
        c2p[0].insert(ch.chunk_id, banks[0].ingest_live_kv(&ink.eng, toks, ch.chunk_id as u32, 1, 0, ch.t_valid as u64, u64::MAX));
        kept_toks[0].insert(ch.chunk_id, toks[1..].to_vec());
        tok_counts_sum[0] += l - 1;

        for ai in 1..n_arms {
            let pos_list = arm_positions[ai];
            let pids = ingest_selected_multi(&mut banks[ai], &ink.eng, toks, pos_list, ch.chunk_id as u32, ch.t_valid as u64);
            c2p[ai].insert(ch.chunk_id, pids);
            kept_toks[ai].insert(ch.chunk_id, pos_list.iter().map(|&p| toks[p]).collect());
            tok_counts_sum[ai] += pos_list.len();
        }
        ink.switch(home).unwrap(); ink.drop_session(s).unwrap();
    }

    let hyb = HybridRouterV2::build(&banks[0], &ink.tk, true, false, false, 4, 1.0, false);
    let f1_sys_toks = ink.encode(F1_SYS_PREFIX, true);

    let mut ex_hits = vec![0usize; n_arms];
    let mut co_hits = vec![0usize; n_arms];
    let mut alnum_eq_hits = vec![0usize; n_arms]; // matches hex digits even if hyphens omitted
    let mut hit_caps = vec![0usize; n_arms];
    let mut digest_exact_surv = vec![0usize; n_arms];
    let mut hex_alnum_surv = vec![0usize; n_arms];
    let mut pass_ex_vecs: Vec<Vec<bool>> = (0..n_arms).map(|_| Vec::with_capacity(48)).collect();
    let mut gold_routed_n = 0usize;
    let mut trace_w = BufWriter::new(File::create(out.join("results/d2_payload_vs_glue_traces.jsonl")).unwrap());

    for ep in &verb_eps {
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep.prompt), true);
        let mut f_toks = f1_sys_toks.clone(); f_toks.extend_from_slice(&u_toks);
        let q_toks = ink.encode(&ep.prompt, false);
        let ql5 = capture_q_l5(&mut ink, home, &ep.prompt);
        let routed_docs = route_m5b_docs_only(&hyb, &banks[0], &c2p[0], &ep.bank_chunk_ids, &ql5, &ep.prompt, &q_toks, 2);
        if routed_docs.iter().any(|&(c, _)| c == ep.gold_chunk_id) { gold_routed_n += 1; }

        let ans_low = ep.answer.to_ascii_lowercase();
        let ans_hex: String = ans_low.chars().filter(|c| c.is_ascii_alphanumeric()).collect();

        for ai in 0..n_arms {
            let mut dec_b = Vec::new();
            for &t in &kept_toks[ai][&ep.gold_chunk_id] { dec_b.extend_from_slice(&ink.tk.decode_bytes(t)); }
            let surv_str = String::from_utf8_lossy(&dec_b).to_ascii_lowercase();
            let surv_hex: String = surv_str.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            let exact_intact = surv_str.contains(&ans_low);
            let hex_intact = surv_hex.contains(&ans_hex);
            if exact_intact { digest_exact_surv[ai] += 1; }
            if hex_intact { hex_alnum_surv[ai] += 1; }

            let s = ink.new_session(2048).unwrap(); ink.switch(s).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
            for &(cid, pi_d) in &routed_docs {
                let b = B0_ZRK3 + pi_d.max(1e-10).ln();
                let ps = &c2p[ai][&cid];
                for &p in ps { pages.push(p); biases.push(b); pis.push(pi_d / ps.len().max(1) as f32); }
            }
            mount_zrk3(&ink, &banks[ai], &pages, &biases, &pis);
            ink.prefill(&f_toks).unwrap();
            let (ans, ng, hc) = decode_greedy_m5b(&mut ink, f_toks.len(), MAX_NEW_VERBATIM);
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.switch(home).unwrap(); ink.drop_session(s).unwrap();

            let (ex, co) = grade_m5b_esc(&ans, &ep.answer);
            let pred_hex: String = normalize_m5b(&ans).chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            let hex_match = pred_hex == ans_hex || pred_hex.contains(&ans_hex);
            if ex { ex_hits[ai] += 1; }
            if co { co_hits[ai] += 1; }
            if hex_match { alnum_eq_hits[ai] += 1; }
            if hc { hit_caps[ai] += 1; }
            pass_ex_vecs[ai].push(ex);

            writeln!(
                trace_w,
                "{{\"id\": \"{}\", \"arm\": \"{}\", \"prompt_toks\": {}, \"gen_toks\": {ng}, \"hit_cap\": {hc}, \"gold_digest_exact_intact\": {exact_intact}, \"gold_hex_alnum_intact\": {hex_intact}, \"pred\": \"{}\", \"gold\": \"{}\", \"pass_exact\": {ex}, \"pass_contains\": {co}, \"pass_hex_alnum\": {hex_match}}}",
                ep.ep_id, arm_names[ai], f_toks.len(), json_esc(&ans), json_esc(&ep.answer)
            ).unwrap();
        }
    }
    trace_w.flush().unwrap();

    let n_v = verb_eps.len();
    let n_ch = kept_chunks.len() as f64;
    let n_lc = n_ledger_chunks.max(1) as f64;
    eprintln!("\n=== D2 PAYLOAD-INTACT VS SYNTACTIC-GLUE-DROP CONTROL (H-M5b N={n_v}, max_new={MAX_NEW_VERBATIM}, gold_routed={gold_routed_n}/{n_v}, {:.1}s) ===", t_global.elapsed().as_secs_f64());
    eprintln!("  Mean local glue tokens dropped per ledger chunk (n={n_ledger_chunks}) = {:.2} (min={}) | mean all glue tokens dropped = {:.2}",
        local_glue_removed_sum as f64 / n_lc, min_local_glue_removed, all_glue_removed_sum as f64 / n_lc);

    let mut rows = Vec::new();
    for ai in 0..n_arms {
        let m_toks = tok_counts_sum[ai] as f64 / n_ch;
        let kib = m_toks * BYTES_PER_TOKEN_ZRK3 / 1024.0;
        let ex_acc = ex_hits[ai] as f64 / n_v as f64;
        let co_acc = co_hits[ai] as f64 / n_v as f64;
        let hx_acc = alnum_eq_hits[ai] as f64 / n_v as f64;
        let (wlo, whi) = wilson_ci_95(ex_hits[ai], n_v);
        let (n10, n01, p_vs_full) = mcnemar_exact_p(&pass_ex_vecs[0], &pass_ex_vecs[ai]);
        eprintln!(
            "  {:<42} | M={:5.1} ({:6.1} KiB) | exact={:2}/{n_v} ({:.4} [{:.3},{:.3}]) cont={:2}/{n_v} hex_alnum={:2}/{n_v} | intact(exact={:2}, hex={:2}) | hc={:2} | vs Full: ({n10},{n01}) p={p_vs_full:.6}",
            arm_names[ai], m_toks, kib, ex_hits[ai], ex_acc, wlo, whi, co_hits[ai], alnum_eq_hits[ai],
            digest_exact_surv[ai], hex_alnum_surv[ai], hit_caps[ai]
        );
        rows.push(format!(
            "    \"{}\": {{\"mean_toks_per_chunk\": {m_toks:.2}, \"kib_per_chunk_8slot_q8\": {kib:.1}, \"verbatim_exact_hits\": {}, \"verbatim_exact_acc\": {ex_acc:.4}, \"exact_wilson95\": [{wlo:.4}, {whi:.4}], \"verbatim_contains_hits\": {}, \"verbatim_contains_acc\": {co_acc:.4}, \"hex_alnum_match_hits\": {}, \"hex_alnum_match_acc\": {hx_acc:.4}, \"gold_digest_exact_intact_count\": {}, \"gold_hex_alnum_intact_count\": {}, \"hit_cap_count\": {}, \"hit_cap_rate\": {:.4}, \"mcnemar_vs_full\": {{\"full_only_n10\": {n10}, \"arm_only_n01\": {n01}, \"p_exact\": {p_vs_full:.6}}}}}",
            arm_names[ai], ex_hits[ai], co_hits[ai], alnum_eq_hits[ai],
            digest_exact_surv[ai], hex_alnum_surv[ai], hit_caps[ai], hit_caps[ai] as f64 / n_v as f64
        ));
    }

    let (lg_vs_mini_10, lg_vs_mini_01, lg_vs_mini_p) = mcnemar_exact_p(&pass_ex_vecs[2], &pass_ex_vecs[1]);
    let (ag_vs_mini_10, ag_vs_mini_01, ag_vs_mini_p) = mcnemar_exact_p(&pass_ex_vecs[3], &pass_ex_vecs[1]);
    let (pm2_vs_po_10, pm2_vs_po_01, pm2_vs_po_p) = mcnemar_exact_p(&pass_ex_vecs[5], &pass_ex_vecs[4]);
    let (ent_vs_pm2_10, ent_vs_pm2_01, ent_vs_pm2_p) = mcnemar_exact_p(&pass_ex_vecs[6], &pass_ex_vecs[5]);

    let full_json = format!(
        "{{\n  \"deliverable\": \"H_M6a_Deliverable_2_Payload_Intact_vs_Glue_Drop_Control\",\n  \"model\": \"{model_path}\",\n  \"cost_usd\": 0.0,\n  \"total_elapsed_s\": {:.1},\n  \"n_verbatim\": {n_v},\n  \"max_new_tokens\": {MAX_NEW_VERBATIM},\n  \"gold_routed_top2_count\": {gold_routed_n},\n  \"mean_local_glue_tokens_dropped_per_chunk\": {:.2},\n  \"min_local_glue_tokens_dropped_per_chunk\": {min_local_glue_removed},\n  \"mean_all_glue_tokens_dropped_per_chunk\": {:.2},\n  \"traces_path\": \"{out_dir}/results/d2_payload_vs_glue_traces.jsonl\",\n  \"key_pairwise_mcnemar\": {{\n    \"local_glue_dropped_vs_queryblind_m32\": {{\"n10\": {lg_vs_mini_10}, \"n01\": {lg_vs_mini_01}, \"p_exact\": {lg_vs_mini_p:.6}}},\n    \"all_glue_dropped_vs_queryblind_m32\": {{\"n10\": {ag_vs_mini_10}, \"n01\": {ag_vs_mini_01}, \"p_exact\": {ag_vs_mini_p:.6}}},\n    \"payload_pm2_glue_vs_payload_only\": {{\"n10\": {pm2_vs_po_10}, \"n01\": {pm2_vs_po_01}, \"p_exact\": {pm2_vs_po_p:.6}}},\n    \"entity_plus_pm2_vs_payload_pm2\": {{\"n10\": {ent_vs_pm2_10}, \"n01\": {ent_vs_pm2_01}, \"p_exact\": {ent_vs_pm2_p:.6}}}\n  }},\n  \"arms\": {{\n{}\n  }}\n}}\n",
        t_global.elapsed().as_secs_f64(),
        local_glue_removed_sum as f64 / n_lc,
        all_glue_removed_sum as f64 / n_lc,
        rows.join(",\n")
    );
    fs::write(out.join("results/d2_payload_vs_glue_receipt.json"), full_json).unwrap();
    eprintln!("[D2 Control COMPLETE] Saved results/d2_payload_vs_glue_receipt.json (total {:.1}s)", t_global.elapsed().as_secs_f64());
}
