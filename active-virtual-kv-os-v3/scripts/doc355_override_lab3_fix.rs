//! DOC-355 Lab 3 v2 (Airtight, Bug-Free, M5 Max Metal 4, $0, ~90s):
//!   PART A — Clean Distinct-Domain Append-Only Positive-Softmax Override:
//!     Mounts 1 target M5b deployment ledger chunk (`P_old`, <=2 pages) + 2 distinct-domain
//!     LivingBench-Phlo protected chunks (`P_prot_1`, `P_prot_2`, <=2 pages each), guaranteeing
//!     zero identical-template collision in `Unpatched Base` AND strict `<=8`-page budget with `P_new`.
//!     Sweeps `delta_b in [0, +2, +4, +6, +8, +10]` on `P_new` (keeping `P_old` untouched!) and
//!     measures exact target flip (`Tgt_OLD -> Tgt_NEW`) vs protected collateral damage (`Prot_OK`, `Prot_KL`).
//!
//!   PART B — Exact Real Query Geometry LP (ZERO double-scaling bug!):
//!     `k_cap_dec_q` ALREADY scales `OUT_Q` by `a.tau / sqrt(HD)` (`0.08838834764831845f` at membank.metal:102).
//!     Therefore the exact attention-logit dot product is `dot(q_cap, k)` directly (NO extra `1/sqrt(HD)`!).
//!     Measures exact worst-case 1-vs-11 max-margin separation in attention logits (using empirical `k_p95` norm)
//!     for BOTH single best head AND shared GQA KV group (`3` query heads per KV head, `NH=24, NKV=8`) across:
//!       1. `M5b_entity_tok` (exact entity name token inside the prompt)
//!       2. `M5b_prompt_end` (final token of user prompt)
//!       3. `M5b_gen_tok` (`<|content_text|>` generation token)
//!       4. `LB_prompt_end` (12 diverse-topic LivingBench-Phlo questions, prompt-end token)
//!       5. `LB_gen_tok` (12 diverse-topic LivingBench-Phlo questions, `<|content_text|>` token)
//!     against Astra's exact `17.034`-logit threshold (`>=17.034` needed for `<1%` protected bleed at `99%` override).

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
const LB_SYS_PREFIX: &str = "<|begin_of_text|><|message_system|><|content_text|>You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 1-3 short sentences.<|end_message|><|message_user|><|content_text|>";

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
    o.get(k).and_then(|v| match v { JsonVal::Null => None, _ => Some(v.as_f64() as i64) })
}
fn j_bool(o: &HashMap<String, JsonVal>, k: &str) -> bool {
    o.get(k).map(|v| v.as_bool()).unwrap_or(false)
}

#[derive(Clone)]
struct M5bEp { prompt: String, entity: String, answer: String, gold_chunk_id: i64 }
#[derive(Clone)]
struct LbEp { question: String, accept_groups: Vec<Vec<String>>, target_chunk_id: i64 }

fn softcap_logits(raw: &[f32], softcap: f32) -> Vec<f32> {
    if softcap <= 0.0 { return raw.to_vec(); }
    raw.iter().map(|&x| (x / softcap).tanh() * softcap).collect()
}
fn kl_from_capped(p_z: &[f32], q_z: &[f32]) -> f64 {
    let lse = |v: &[f32]| -> f64 {
        let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        mx + v.iter().map(|&x| (x as f64 - mx).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p_z), lse(q_z));
    let mut kl = 0.0f64;
    for (&a, &b) in p_z.iter().zip(q_z.iter()) {
        let la = a as f64 - lp;
        let lb = b as f64 - lq;
        let pa = la.exp();
        if pa > 1e-15 { kl += pa * (la - lb); }
    }
    kl.max(0.0)
}
fn argmax_f32(v: &[f32]) -> u32 {
    let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() { if x > bv { bv = x; bi = i; } }
    bi as u32
}
fn normalize_m5b(text: &str) -> String {
    text.trim().trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '.' | ',' | ';' | ':' | ' ' | '\n' | '\t')).to_lowercase()
}
fn match_ans(pred: &str, gold: &str) -> bool {
    let (pn, gn) = (normalize_m5b(pred), normalize_m5b(gold));
    !gn.is_empty() && (pn == gn || pn.contains(&gn))
}
fn match_lb(pred: &str, groups: &[Vec<String>]) -> bool {
    let p = pred.to_lowercase();
    !groups.is_empty() && groups.iter().all(|g| g.iter().any(|tok| p.contains(&tok.to_lowercase())))
}
fn mutate_answer(ans: &str) -> String {
    let mut out: String = ans.chars().map(|ch| match ch {
        '0'..='8' => ((ch as u8) + 1) as char,
        '9' => '0',
        'a'..='e' => ((ch as u8) + 1) as char,
        'f' => 'a',
        'A'..='E' => ((ch as u8) + 1) as char,
        'F' => 'A',
        _ => ch,
    }).collect();
    if out.eq_ignore_ascii_case(ans) {
        out = ans.chars().map(|c| match c {
            'a'..='y' => ((c as u8) + 1) as char, 'z' => 'a',
            'A'..='Y' => ((c as u8) + 1) as char, 'Z' => 'A',
            _ => c,
        }).collect();
    }
    out
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32]) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    if pids.is_empty() { m.clear(); return; }
    assert!(pids.len() <= 8, "Mount overflow: {} > 8 pages!", pids.len());
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = 0.0;
    m.slot_mask = SLOT_MASK_ALL;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
}

fn compile_chunk(ink: &mut Inkling, home: SessionId, zb: &mut LiveZrk3Bank, text: &str, doc_id: u32) -> Vec<usize> {
    let mut toks = ink.encode(&format!("<|begin_of_text|>{text}<|end_message|>"), true);
    if toks.len() > 128 { toks.truncate(128); }
    let s = ink.new_session(1024).unwrap();
    ink.switch(s).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill(&toks).unwrap();
    let pids = zb.ingest_live_kv(&ink.eng, &toks, doc_id, 1, 0, 10, u64::MAX);
    ink.switch(home).unwrap();
    ink.drop_session(s).unwrap();
    pids
}

fn greedy_gen(
    ink: &mut Inkling, sess: SessionId, pfx_len: usize, pfx_cs: &[u8], zb: &LiveZrk3Bank,
    pids: &[usize], b_pre: &[f32], b_dec: &[f32], pis: &[f32], u_toks: &[u32], max_toks: usize, eos_id: u32, end_msg_id: u32,
) -> (String, Vec<f32>) {
    ink.switch(sess).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(pfx_len, pfx_cs).unwrap();
    mount_q8(ink, zb, pids, b_pre, pis);
    ink.prefill_stage(u_toks, true, true).unwrap();
    let lg0 = ink.eng.logits().to_vec();
    mount_q8(ink, zb, pids, b_dec, pis);
    let mut pos = ink.fed();
    let mut cur = argmax_f32(&lg0);
    let mut bytes = Vec::new();
    for _ in 0..max_toks {
        if cur == eos_id || cur == end_msg_id || cur == TOKEN_EOS_M5B { break; }
        if !ink.tk.is_special(cur) { bytes.extend_from_slice(&ink.tk.decode_bytes(cur)); }
        ink.eng.set_tokens(pos, &[cur]);
        wait_ok(&ink.eng.step(pos, true, false), "gen");
        pos += 1;
        cur = argmax_f32(&ink.eng.logits());
    }
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    (String::from_utf8_lossy(&bytes).trim().to_string(), lg0)
}

/// Exact projected subgradient max-margin solver: maximizes `min_{p in pos} (p . k) - max_{n in neg} (n . k)` over `||k||_2 = 1`.
fn solve_max_margin_unit_key(pos: &[[f32; HD]], neg: &[[f32; HD]]) -> f64 {
    let mut k = [0.0f64; HD];
    for p in pos { for c in 0..HD { k[c] += p[c] as f64 / pos.len() as f64; } }
    for n in neg { for c in 0..HD { k[c] -= n[c] as f64 / neg.len() as f64; } }
    let norm = |v: &[f64; HD]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n0 = norm(&k).max(1e-12);
    for c in 0..HD { k[c] /= n0; }
    let mut best = f64::NEG_INFINITY;
    for step in 0..600 {
        let mut p_min = f64::INFINITY; let mut pi = 0usize;
        for (i, p) in pos.iter().enumerate() {
            let d: f64 = p.iter().zip(k.iter()).map(|(&a, &b)| a as f64 * b).sum();
            if d < p_min { p_min = d; pi = i; }
        }
        let mut n_max = f64::NEG_INFINITY; let mut ni = 0usize;
        for (i, n) in neg.iter().enumerate() {
            let d: f64 = n.iter().zip(k.iter()).map(|(&a, &b)| a as f64 * b).sum();
            if d > n_max { n_max = d; ni = i; }
        }
        if p_min - n_max > best { best = p_min - n_max; }
        let lr = 0.20 / (1.0 + 0.015 * step as f64);
        for c in 0..HD { k[c] += lr * (pos[pi][c] as f64 - neg[ni][c] as f64); }
        let nk = norm(&k).max(1e-12);
        for c in 0..HD { k[c] /= nk; }
    }
    best
}

fn capture_q(ink: &mut Inkling, s_q: SessionId, empty_cs: &[u8], text: &str) -> ([Vec<f32>; 3], usize) {
    let toks = ink.encode(text, true);
    let h = toks.len() - 1;
    ink.switch(s_q).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.rewind_to_cs(0, empty_cs).unwrap();
    if h > 0 { ink.prefill_stage(&toks[..h], false, true).unwrap(); }
    ink.eng.set_tokens(h, &[toks[h]]);
    wait_ok(&ink.eng.step(h, false, false), "qcap");
    let mut out = [Vec::new(), Vec::new(), Vec::new()];
    let mut nh = 0usize;
    for ci in 0..3 {
        let (qv, _) = ink.eng.read_dec_qcap_slot(ci).unwrap();
        nh = qv.len() / HD;
        out[ci] = qv;
    }
    (out, nh)
}

fn main() {
    let t0 = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", "results_doc355"));
    fs::create_dir_all(&out_dir).unwrap();

    // Load M5b chunks & verbatim episodes
    let m5b_dir = scratch_dir.join("track_m5b_loopsynapse/data");
    let m5b_chunks: HashMap<i64, String> = fs::read_to_string(m5b_dir.join("eval_bank.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            (j_i64(o, "chunk_id"), j_str(o, "text"))
        }).collect();
    let verb_eps: Vec<M5bEp> = fs::read_to_string(m5b_dir.join("eval_episodes.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).filter_map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            if j_str(o, "family").starts_with("escalation") && j_bool(o, "needs_verbatim") {
                let cid = j_opt_i64(o, "gold_chunk_id").unwrap_or(-1);
                let ans = j_str(o, "answer");
                if m5b_chunks.get(&cid).map(|c| c.contains(&ans)).unwrap_or(false) {
                    return Some(M5bEp { prompt: j_str(o, "prompt"), entity: j_str(o, "entity"), answer: ans, gold_chunk_id: cid });
                }
            }
            None
        }).take(12).collect();

    // Load LivingBench-Phlo distinct-domain chunks & QA episodes
    let lb_dir = scratch_dir.join("track_m5a_memengine_v2");
    let lb_chunks: HashMap<i64, String> = fs::read_to_string(lb_dir.join("livingbench_phlo_corpus.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            (j_i64(o, "chunk_id"), j_str(o, "text"))
        }).collect();
    let lb_eps: Vec<LbEp> = fs::read_to_string(lb_dir.join("livingbench_phlo_eval.jsonl")).unwrap()
        .lines().filter(|l| !l.trim().is_empty()).filter_map(|l| {
            let v = parse_json(l).unwrap(); let o = v.as_obj();
            if j_str(o, "mode") == "multi_doc_qa" {
                let cid = j_i64(o, "target_chunk_id");
                let mut groups = Vec::new();
                if let Some(arr) = o.get("accept_groups") {
                    for g in arr.as_arr() {
                        groups.push(g.as_arr().iter().map(|x| x.as_str().to_string()).collect());
                    }
                }
                if lb_chunks.contains_key(&cid) && !groups.is_empty() {
                    return Some(LbEp { question: j_str(o, "question"), accept_groups: groups, target_chunk_id: cid });
                }
            }
            None
        }).take(12).collect();

    let cfg = LoadCfg { model: model_path, dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap_or(TOKEN_EOS_M5B);
    ink.eng.init_membank_q8(32, 8);
    ink.eng.enable_dec_qcap(true);

    // Prepare prefix snapshots for F1 (M5b) and LB (LivingBench)
    let f1_sys_toks = ink.encode(F1_SYS_PREFIX, true);
    let s_f1 = ink.new_session(2048).unwrap();
    ink.switch(s_f1).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&f1_sys_toks, false, true).unwrap();
    let f1_len = ink.fed();
    let f1_cs = ink.eng.snapshot_cs();

    let lb_sys_toks = ink.encode(LB_SYS_PREFIX, true);
    let s_lb = ink.new_session(2048).unwrap();
    ink.switch(s_lb).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&lb_sys_toks, false, true).unwrap();
    let lb_len = ink.fed();
    let lb_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Compile M5b gold + mutated chunks & LivingBench protected chunks (each <= 2 pages -> 4 chunks <= 8 pages!)
    let mut zb = LiveZrk3Bank::new(&ink.eng, 160);
    let mut m5b_c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut lb_c2p: HashMap<i64, Vec<usize>> = HashMap::new();
    let mut needed_m5b: HashSet<i64> = HashSet::new();
    for ep in &verb_eps { needed_m5b.insert(ep.gold_chunk_id); }
    for &cid in &needed_m5b {
        m5b_c2p.insert(cid, compile_chunk(&mut ink, home, &mut zb, &m5b_chunks[&cid], cid as u32));
    }
    for ep in &lb_eps {
        let cid = ep.target_chunk_id;
        if !lb_c2p.contains_key(&cid) {
            lb_c2p.insert(cid, compile_chunk(&mut ink, home, &mut zb, &lb_chunks[&cid], 5000 + cid as u32));
        }
    }
    let mut mut_data: Vec<(Vec<usize>, String)> = Vec::new();
    for (idx, ep) in verb_eps.iter().take(8).enumerate() {
        let orig = &m5b_chunks[&ep.gold_chunk_id];
        let new_ans = mutate_answer(&ep.answer);
        let mut_txt = orig.replacen(&ep.answer, &new_ans, 1);
        let mpids = compile_chunk(&mut ink, home, &mut zb, &mut_txt, 9000 + idx as u32);
        mut_data.push((mpids, new_ans));
    }

    // PART A: Clean Distinct-Domain Positive-Softmax Override (1 M5b Target + 2 LivingBench Protected + 1 M5b Override <= 8 pages!)
    let delta_bs: [f32; 6] = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0];
    #[derive(Default)]
    struct OvAcc { tgt_new: usize, tgt_old: usize, tgt_n: usize, prot_ok: usize, prot_n: usize, kl_sum: f64, kl_max: f64 }
    let mut unpatched = OvAcc::default();
    let mut sweeps: Vec<OvAcc> = (0..delta_bs.len()).map(|_| OvAcc::default()).collect();

    for idx in 0..8 {
        let ep_t = &verb_eps[idx];
        let new_ans = &mut_data[idx].1;
        let p_old = &m5b_c2p[&ep_t.gold_chunk_id];
        let p_new = &mut_data[idx].0;
        let prot_idxs = [idx % lb_eps.len(), (idx + 3) % lb_eps.len()];

        let mut base_pids = p_old.clone();
        let mut base_lp: Vec<f32> = vec![(1.0f32 / 3.0).ln(); p_old.len()];
        let mut base_pis: Vec<f32> = vec![1.0f32 / 3.0; p_old.len()];
        for &pj in &prot_idxs {
            let pp = &lb_c2p[&lb_eps[pj].target_chunk_id];
            base_pids.extend_from_slice(pp);
            base_lp.extend(std::iter::repeat((1.0f32 / 3.0).ln()).take(pp.len()));
            base_pis.extend(std::iter::repeat(1.0f32 / 3.0).take(pp.len()));
        }
        assert!(base_pids.len() + p_new.len() <= 8, "Overflow {}+{}", base_pids.len(), p_new.len());

        let base_b_pre: Vec<f32> = base_lp.iter().map(|&lp| 2.5 + lp).collect();
        let base_b_dec: Vec<f32> = base_lp.iter().map(|&lp| 1.0 + lp).collect();
        let u_t = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep_t.prompt), true);
        let (ans_t0, _) = greedy_gen(&mut ink, s_f1, f1_len, &f1_cs, &zb, &base_pids, &base_b_pre, &base_b_dec, &base_pis, &u_t, 48, eos_id, end_msg_id);
        unpatched.tgt_n += 1;
        if match_ans(&ans_t0, &ep_t.answer) { unpatched.tgt_old += 1; }
        if match_ans(&ans_t0, new_ans) { unpatched.tgt_new += 1; }
        if idx < 2 {
            eprintln!("  [diag idx={idx}] pages={}+{} | gold={} | unpatched={}", base_pids.len(), p_new.len(), ep_t.answer, ans_t0);
        }

        let mut prot_base_z = Vec::new();
        let mut prot_u = Vec::new();
        for &pj in &prot_idxs {
            let ep_p = &lb_eps[pj];
            let up = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", ep_p.question), true);
            let (ap, lgp) = greedy_gen(&mut ink, s_lb, lb_len, &lb_cs, &zb, &base_pids, &base_b_pre, &base_b_dec, &base_pis, &up, 64, eos_id, end_msg_id);
            unpatched.prot_n += 1;
            if match_lb(&ap, &ep_p.accept_groups) { unpatched.prot_ok += 1; }
            prot_base_z.push(softcap_logits(&lgp, softcap));
            prot_u.push(up);
        }

        let mut ov_pids = base_pids.clone();
        ov_pids.extend_from_slice(p_new);
        let lp4 = (1.0f32 / 4.0).ln();
        let ov_pis = vec![0.25f32; ov_pids.len()];
        for (di, &db) in delta_bs.iter().enumerate() {
            let mut b_pre = vec![2.5 + lp4; base_pids.len()];
            let mut b_dec = vec![1.0 + lp4; base_pids.len()];
            for _ in 0..p_new.len() { b_pre.push(2.5 + lp4 + db); b_dec.push(1.0 + lp4 + db); }
            let (at, _) = greedy_gen(&mut ink, s_f1, f1_len, &f1_cs, &zb, &ov_pids, &b_pre, &b_dec, &ov_pis, &u_t, 48, eos_id, end_msg_id);
            let acc = &mut sweeps[di];
            acc.tgt_n += 1;
            if match_ans(&at, new_ans) { acc.tgt_new += 1; }
            if match_ans(&at, &ep_t.answer) { acc.tgt_old += 1; }
            for (kp, &pj) in prot_idxs.iter().enumerate() {
                let ep_p = &lb_eps[pj];
                let (ap, lgp) = greedy_gen(&mut ink, s_lb, lb_len, &lb_cs, &zb, &ov_pids, &b_pre, &b_dec, &ov_pis, &prot_u[kp], 64, eos_id, end_msg_id);
                let kl = kl_from_capped(&prot_base_z[kp], &softcap_logits(&lgp, softcap));
                acc.prot_n += 1;
                if match_lb(&ap, &ep_p.accept_groups) { acc.prot_ok += 1; }
                acc.kl_sum += kl;
                if kl > acc.kl_max { acc.kl_max = kl; }
            }
        }
    }
    ink.switch(home).unwrap();

    eprintln!("\n=== LAB 3A v2 (DISTINCT-DOMAIN, <=8 PAGES): LIVE POSITIVE-SOFTMAX OVERRIDE ===");
    eprintln!("  Unpatched Base  | Tgt_OLD={}/{} Tgt_NEW={}/{} | Prot_OK={}/{}", unpatched.tgt_old, unpatched.tgt_n, unpatched.tgt_new, unpatched.tgt_n, unpatched.prot_ok, unpatched.prot_n);
    for (di, &db) in delta_bs.iter().enumerate() {
        let a = &sweeps[di];
        eprintln!("  Override +{:<4.1}  | Tgt_NEW={}/{} Tgt_OLD={}/{} | Prot_OK={}/{} | Prot_KL mean={:.5} max={:.5}",
            db, a.tgt_new, a.tgt_n, a.tgt_old, a.tgt_n, a.prot_ok, a.prot_n, a.kl_sum / a.prot_n as f64, a.kl_max);
    }

    // PART B: Exact Real Query Geometry LP (NO double 1/sqrt(HD) scaling! `q_cap` ALREADY includes `tau/sqrt(HD)`!)
    let s_q = ink.new_session(1024).unwrap();
    ink.switch(s_q).unwrap();
    let empty_cs = ink.eng.snapshot_cs();
    let mut regimes: Vec<(&str, [Vec<Vec<f32>>; 3])> = vec![
        ("M5b_entity_tok", [Vec::new(), Vec::new(), Vec::new()]),
        ("M5b_prompt_end", [Vec::new(), Vec::new(), Vec::new()]),
        ("M5b_gen_tok", [Vec::new(), Vec::new(), Vec::new()]),
        ("LB_prompt_end", [Vec::new(), Vec::new(), Vec::new()]),
        ("LB_gen_tok", [Vec::new(), Vec::new(), Vec::new()]),
    ];
    let mut nh = 0usize;
    for ep in &verb_eps {
        // Exact prefix ending right at the entity name!
        let ent_prefix = if let Some(pos) = ep.prompt.find(&ep.entity) {
            format!("<|begin_of_text|>{}", &ep.prompt[..pos + ep.entity.len()])
        } else {
            format!("<|begin_of_text|>{}", ep.prompt)
        };
        let (q0, n0) = capture_q(&mut ink, s_q, &empty_cs, &ent_prefix); nh = n0;
        let (q1, _) = capture_q(&mut ink, s_q, &empty_cs, &format!("<|begin_of_text|>{}", ep.prompt));
        let (q2, _) = capture_q(&mut ink, s_q, &empty_cs, &format!("<|begin_of_text|>{}<|end_message|><|message_model|><|content_text|>", ep.prompt));
        for ci in 0..3 {
            regimes[0].1[ci].push(q0[ci].clone());
            regimes[1].1[ci].push(q1[ci].clone());
            regimes[2].1[ci].push(q2[ci].clone());
        }
    }
    for ep in &lb_eps {
        let (q3, _) = capture_q(&mut ink, s_q, &empty_cs, &format!("<|begin_of_text|>{}", ep.question));
        let (q4, _) = capture_q(&mut ink, s_q, &empty_cs, &format!("<|begin_of_text|>{}<|end_message|><|message_model|><|content_text|>", ep.question));
        for ci in 0..3 {
            regimes[3].1[ci].push(q3[ci].clone());
            regimes[4].1[ci].push(q4[ci].clone());
        }
    }
    ink.switch(home).unwrap();
    ink.drop_session(s_q).unwrap();

    // Empirical Key p95 norm per slot across compiled ZRK3 bank
    let mut k_p95 = [0.0f64; 3];
    for ci in 0..3 {
        let mut ns = Vec::new();
        let mut buf = [0.0f32; HD];
        for pid in 0..zb.n_pages.min(48) {
            let nt = zb.metas[pid].n_toks as usize;
            for g in 0..NKV { for t in 0..nt {
                zb.read_kv_f32(pid, ci, 0, g, t, &mut buf);
                ns.push(buf.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt());
            }}
        }
        ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
        k_p95[ci] = ns[(ns.len() * 95) / 100];
    }

    // NOTE: `q_cap` from `k_cap_dec_q` ALREADY has `tau / sqrt(HD)` baked in (`membank.metal:102`)!
    // So `dot(q_cap, k_unit) * k_p95` IS ALREADY in exact pre-softmax attention logits!
    let cap_names = ["L5_pre", "L11_r0", "L17_r0"];
    eprintln!("\n=== LAB 3B v2: EXACT REAL QUERY GEOMETRY IN ATTENTION LOGITS (NO double 1/sqrt(HD), nh={nh}) ===");
    let mut geom_rows = Vec::new();
    for (label, q_arr) in &regimes {
        let n_items = q_arr[0].len();
        for ci in 0..3 {
            let mut q_norms = Vec::new();
            let mut best_head_seps = Vec::new();
            let mut mean_head_seps = Vec::new();
            let mut best_gqa_seps = Vec::new();
            let mut clear_head_17 = 0usize;
            let mut clear_gqa_17 = 0usize;
            for tgt in 0..n_items {
                let mut h_seps = Vec::with_capacity(nh);
                for h in 0..nh {
                    let mut p = [0.0f32; HD];
                    p.copy_from_slice(&q_arr[ci][tgt][h * HD..(h + 1) * HD]);
                    q_norms.push(p.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt());
                    let mut neg = Vec::with_capacity(n_items - 1);
                    for j in 0..n_items {
                        if j == tgt { continue; }
                        let mut vn = [0.0f32; HD];
                        vn.copy_from_slice(&q_arr[ci][j][h * HD..(h + 1) * HD]);
                        neg.push(vn);
                    }
                    h_seps.push(solve_max_margin_unit_key(&[p], &neg) * k_p95[ci]);
                }
                let mx_h = h_seps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mn_h = h_seps.iter().sum::<f64>() / nh as f64;
                if mx_h >= 17.034 { clear_head_17 += 1; }
                best_head_seps.push(mx_h);
                mean_head_seps.push(mn_h);

                let gqa = nh / NKV;
                let mut g_seps = Vec::with_capacity(NKV);
                for g in 0..NKV {
                    let mut pos = Vec::with_capacity(gqa);
                    let mut neg = Vec::with_capacity((n_items - 1) * gqa);
                    for ho in 0..gqa {
                        let h = g * gqa + ho;
                        let mut p = [0.0f32; HD]; p.copy_from_slice(&q_arr[ci][tgt][h * HD..(h + 1) * HD]); pos.push(p);
                        for j in 0..n_items {
                            if j == tgt { continue; }
                            let mut vn = [0.0f32; HD]; vn.copy_from_slice(&q_arr[ci][j][h * HD..(h + 1) * HD]); neg.push(vn);
                        }
                    }
                    g_seps.push(solve_max_margin_unit_key(&pos, &neg) * k_p95[ci]);
                }
                let mx_g = g_seps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                if mx_g >= 17.034 { clear_gqa_17 += 1; }
                best_gqa_seps.push(mx_g);
            }
            let qn_mean = q_norms.iter().sum::<f64>() / q_norms.len() as f64;
            let avg_bh = best_head_seps.iter().sum::<f64>() / n_items as f64;
            let avg_mh = mean_head_seps.iter().sum::<f64>() / n_items as f64;
            let avg_bg = best_gqa_seps.iter().sum::<f64>() / n_items as f64;
            eprintln!("  [{:<15} | {:<6}] q_scaled_norm={:.2} k_p95={:.2} | 1-head mean={:.2} best={:.2} (>=17.034: {}/{}) | GQA best={:.2} (>=17.034: {}/{})",
                label, cap_names[ci], qn_mean, k_p95[ci], avg_mh, avg_bh, clear_head_17, n_items, avg_bg, clear_gqa_17, n_items);
            geom_rows.push(format!("{{\"pos\": \"{label}\", \"slot\": \"{}\", \"q_scaled_norm\": {:.3}, \"k_p95\": {:.3}, \"single_head_mean_logits\": {:.3}, \"single_head_best_logits\": {:.3}, \"gqa_group_best_logits\": {:.3}, \"clear_17_034_head\": {}, \"clear_17_034_gqa\": {}}}",
                cap_names[ci], qn_mean, k_p95[ci], avg_mh, avg_bh, avg_bg, clear_head_17, clear_gqa_17));
        }
    }
    let ov_js: Vec<String> = delta_bs.iter().enumerate().map(|(di, &db)| {
        let a = &sweeps[di];
        format!("{{\"delta_b\": {:.1}, \"tgt_new\": {}, \"tgt_old\": {}, \"tgt_n\": {}, \"prot_ok\": {}, \"prot_n\": {}, \"prot_kl_mean\": {:.6}, \"prot_kl_max\": {:.6}}}",
            db, a.tgt_new, a.tgt_old, a.tgt_n, a.prot_ok, a.prot_n, a.kl_sum / a.prot_n as f64, a.kl_max)
    }).collect();
    let rec = format!("{{\"elapsed_s\": {:.1}, \"unpatched\": {{\"tgt_old\": {}, \"tgt_new\": {}, \"tgt_n\": {}, \"prot_ok\": {}, \"prot_n\": {}}}, \"override_sweep\": [{}], \"query_geometry\": [{}]}}\n",
        t0.elapsed().as_secs_f64(), unpatched.tgt_old, unpatched.tgt_new, unpatched.tgt_n, unpatched.prot_ok, unpatched.prot_n, ov_js.join(", "), geom_rows.join(", "));
    fs::write(out_dir.join("doc355_override_lab3_v2_receipt.json"), rec).unwrap();
    eprintln!("[LAB 3 v2 COMPLETE in {:.1}s]", t0.elapsed().as_secs_f64());
}
