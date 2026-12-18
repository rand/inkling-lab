//! H-M6g Stage 1B: Exact 2x2 Framing Causality (`{with_source, no_source} x {no_endmsg, with_endmsg}`)
//! & Decode-Bias Sweet-Spot Sweep on Apple M5 Max Metal 4 (`Inkling-2-Mini-Q4_K_M`, `$0` local).
//!
//! Follow-up directly motivated by Stage 1's discovery that:
//!   - `ZRK3_raw_p2.5_unmount` collapsed to 4/60 and `rho_max=0.35` to 17/60 (model reads ZRK3 during decode)
//!   - `ZRK3_clean_b2.5` dropped Echo60 43/60 -> 0/60 and Cap 12/80 -> 0/80 even at b=+2.5 (1,293 vs 2,049 ms)
//!   - `ZRK3_raw_p2.5_d0.0` beat TextRAG_SparseLex on E2E (1,109 vs 1,283 ms) but dropped 3 hard synthesis items
//!
//! Tests 8 orthogonal arms in matched ABAB order on LivingBench-Phlo (N=80, decode_256, Sampler(0.6,40,0.95)):
//!   0: `TextRAG_SparseLex`          (matched ABAB reference bar)
//!   1: `ZRK3_raw_endmsg_b2.5`       (KEEPS [Source:...] + adds <|end_message|>, b=+2.5: tests causality of <|end_message|>)
//!   2: `ZRK3_clean_noend_b2.5`      (removes [Source:...] + NO <|end_message|>, b=+2.5: tests causality of removing header)
//!   3: `ZRK3_raw_endmsg_p2.5_d1.0`  (KEEPS [Source:...] + <|end_message|>, b_pre=+2.5, b_dec=+1.0)
//!   4: `ZRK3_clean_b1.5`            (clean frame + <|end_message|>, static b=+1.5)
//!   5: `ZRK3_clean_b1.0`            (clean frame + <|end_message|>, static b=+1.0)
//!   6: `ZRK3_clean_p2.5_d1.0`       (clean frame + <|end_message|>, b_pre=+2.5, b_dec=+1.0)
//!   7: `ZRK3_clean_p2.5_d0.5`       (clean frame + <|end_message|>, b_pre=+2.5, b_dec=+0.5)

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::router_v2::{decode_toks_lossy, HybridRouterV2, TemporalMode, Zrk3Readable};
use inkling::sampler::Sampler;
use inkling::zrk3::{LiveZrk3Bank, Zrk3PageMeta, SLOT_MASK_ALL, ZRK3_PAGE_BYTES, ZRK3_PAGE_TOKS};
use objc2_metal::MTLBuffer;
use std::collections::HashMap;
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
const EFF_LEX_THR_LB_VAL_CAL: f32 = 39.40;
const LB_SYS_PROMPT: &str = "You are a concise, precise technical engineering assistant. Answer directly and accurately with exact numbers, flags, names, and technical terms in 1-3 short sentences.";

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
    question: String,
    cue: String,
    accept_groups: Vec<Vec<String>>,
    forbid_any: Vec<String>,
}

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String {
    o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default()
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
        } else { out.push(c); }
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
        let v = parse_json(l).unwrap(); let o = v.as_obj();
        let ag = o["accept_groups"].as_arr().iter().map(|g| g.as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect()).collect();
        let fa = o["forbid_any"].as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect();
        LbTask { tid: j_str(o, "id"), mode: j_str(o, "mode"), question: j_str(o, "question"), cue: j_str(o, "cue"), accept_groups: ag, forbid_any: fa }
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

fn grade_lb_clean(task: &LbTask, ans_only: &str) -> bool {
    let lower = ans_only.to_ascii_lowercase();
    let hit_forbid = task.forbid_any.iter().any(|f| match_kw_clean(&lower, f));
    let accept_ok = task.accept_groups.iter().all(|g| g.iter().any(|kw| match_kw_clean(&lower, kw)));
    accept_ok && !hit_forbid
}

fn has_echo_artifact(ans: &str) -> bool {
    let lo = ans.to_ascii_lowercase();
    lo.contains("[source:") || lo.contains("source:") || lo.contains("phlo/docs/") || lo.contains("phlo/scratch/")
}

fn kl_div_logits(p_logits: &[f32], q_logits: &[f32], softcap: f32) -> f64 {
    let cap = |x: f32| -> f64 { if softcap > 0.0 { (softcap as f64) * ((x as f64) / (softcap as f64)).tanh() } else { x as f64 } };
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

fn mean(v: &[f64]) -> f64 { if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32]) {
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = 0.0;
    m.slot_mask = SLOT_MASK_ALL;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
}

fn route_sparse_docs(
    router: &HybridRouterV2, bank: &LiveZrk3Bank, chunk_pages: &HashMap<usize, Vec<usize>>,
    q_text: &str, q_toks: &[u32], temporal: TemporalMode, abst_thr: f32,
) -> (Vec<(u32, f32)>, bool) {
    let n = bank.n_pages;
    let amask = HybridRouterV2::active_mask(bank, temporal, false);
    let lex_scores = router.sparse.score_query(q_text, q_toks, Some(&amask), false, 1.25);
    let mut doc_lex: HashMap<u32, f32> = HashMap::new();
    for p in 0..n {
        if !amask[p] { continue; }
        let ls = lex_scores[p]; let did = bank.metas[p].doc_id;
        doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
    }
    let mut docs: Vec<(u32, f32)> = doc_lex.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_lex = docs.first().map(|x| x.1).unwrap_or(0.0);
    if docs.is_empty() || top_lex < abst_thr { return (Vec::new(), true); }
    let mut sel: Vec<(u32, f32)> = docs.into_iter().take(TOP_K_DOCS).collect();
    if temporal == TemporalMode::HistoricalAudit && !sel.is_empty() {
        let (d0, s0) = sel[0];
        if let Some(p0) = chunk_pages.get(&(d0 as usize)).and_then(|v| v.first().copied()) {
            if let Some(prev_p) = bank.supersedes(p0) {
                let pd = bank.metas[prev_p].doc_id;
                if !sel.iter().any(|x| x.0 == pd) { sel.insert(1, (pd, s0)); } else { for x in &mut sel { if x.0 == pd { x.1 = s0; } } }
            }
            if let Some(next_p) = bank.superseded_by(p0) {
                let nd = bank.metas[next_p].doc_id;
                if !sel.iter().any(|x| x.0 == nd) { sel.insert(1, (nd, s0)); } else { for x in &mut sel { if x.0 == nd { x.1 = s0; } } }
            }
        }
        sel.truncate(TOP_K_DOCS);
    }
    let smax = sel.iter().map(|x| x.1).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = sel.iter().map(|x| (TAU_R_DOC * (x.1 - smax)).clamp(-30.0, 0.0).exp()).collect();
    let z: f32 = exps.iter().sum::<f32>().max(1e-30);
    (sel.iter().zip(exps.iter()).map(|(&(d, _), &e)| (d, e / z)).collect(), false)
}

fn expand_doc_pages(sel_docs: &[(u32, f32)], chunk_pages: &HashMap<usize, Vec<usize>>, b0: f32) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for &(did, pi_d) in sel_docs {
        let doc_bias = b0 + pi_d.max(1e-10).ln();
        if let Some(dpids) = chunk_pages.get(&(did as usize)) {
            let per_p_pi = pi_d / (dpids.len().max(1) as f32);
            for &pid in dpids {
                if pages.len() >= MAX_MOUNT_PAGES { break; }
                pages.push(pid); biases.push(doc_bias); pis.push(per_p_pi);
            }
        }
    }
    (pages, biases, pis)
}

#[derive(Clone, Copy)]
enum FrameMode { RawNoEnd, RawEndMsg, CleanNoEnd, CleanEndMsg }

fn compile_bank_framed(
    ink: &mut Inkling, home: SessionId, chunks: &[LbChunk], mode: FrameMode,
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
        for (ptoks, pmeta, raw) in pd { npids.push(bank.append_precompiled_page(&raw, ptoks, pmeta)); }
        for (idx_o, &op) in old_pids.iter().enumerate() { bank.supersede_in_place(op, npids[idx_o.min(npids.len() - 1)], 2); }
        for &np in &npids { if bank.supersedes[np].is_none() { bank.supersedes[np] = Some(old_pids[0]); } }
        chunk_pages.insert(v2_cid, npids);
    }
    (bank, chunk_pages, t0.elapsed().as_secs_f64())
}

#[derive(Clone, Copy)]
enum ArmSpec {
    TextRag,
    Zrk { bank_idx: usize, b_pre: f32, b_dec: f32 },
}

#[derive(Default)]
struct Acc {
    mem_pass: usize, mem_n: usize, unrel_pass: usize, unrel_n: usize,
    echo_mem: usize, hit_cap: usize, hit_cap_fail: usize,
    ttft_all: Vec<f64>, ttft_mem: Vec<f64>, e2e_all: Vec<f64>, e2e_mem: Vec<f64>,
    gen_all: Vec<f64>, gen_mem: Vec<f64>, kl_unrel: Vec<f64>, misses: Vec<String>,
}

fn main() {
    let t_start = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = PathBuf::from(env_or("PHLO_SCRATCH_DIR", "."));
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", "results"));
    fs::create_dir_all(&out_dir).unwrap();

    let chunks = load_lb_chunks(&scratch_dir.join("track_m5a_memengine_v2/livingbench_phlo_corpus.tsv"));
    let tasks = load_lb_tasks_jsonl(&scratch_dir.join("track_m5a_memengine_v2/livingbench_phlo_eval.jsonl"));

    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap();
    ink.eng.init_membank_q8(32, 8);

    // Compile all 4 exact framing banks: 0=RawNoEnd (for router & TextRAG), 1=RawEndMsg, 2=CleanNoEnd, 3=CleanEndMsg
    let (b0, cp0, s0) = compile_bank_framed(&mut ink, home, &chunks, FrameMode::RawNoEnd);
    let (b1, cp1, s1) = compile_bank_framed(&mut ink, home, &chunks, FrameMode::RawEndMsg);
    let (b2, cp2, s2) = compile_bank_framed(&mut ink, home, &chunks, FrameMode::CleanNoEnd);
    let (b3, cp3, s3) = compile_bank_framed(&mut ink, home, &chunks, FrameMode::CleanEndMsg);
    eprintln!(
        "[Compile 2x2 Framing] raw_noend={}p({s0:.1}s) | raw_endmsg={}p({s1:.1}s) | clean_noend={}p({s2:.1}s) | clean_endmsg={}p({s3:.1}s)",
        b0.n_pages, b1.n_pages, b2.n_pages, b3.n_pages
    );
    let banks = [(&b0, &cp0), (&b1, &cp1), (&b2, &cp2), (&b3, &cp3)];

    let mut router = HybridRouterV2::build(&b0, &ink.tk, false, false, false, 4, 1.0, false);
    for ch in &chunks {
        if ch.situation_keys.is_empty() { continue; }
        if let Some(tpids) = cp0.get(&ch.chunk_id) {
            for sk in &ch.situation_keys {
                let stoks = ink.encode(&format!("<|begin_of_text|>{sk}"), true);
                for &tp in tpids { router.sparse.add_situation_text(tp, sk, &stoks[1..]); }
            }
        }
    }

    let lb_sys_str = format!("<|begin_of_text|><|message_system|><|content_text|>{LB_SYS_PROMPT}<|end_message|><|message_user|><|content_text|>");
    let lb_sys_toks = ink.encode(&lb_sys_str, true);
    let s_cached = ink.new_session(4096).unwrap();
    ink.switch(s_cached).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&lb_sys_toks, false, true).unwrap();
    let lb_sys_len = ink.fed();
    let lb_sys_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    let arms: Vec<(&str, ArmSpec)> = vec![
        ("TextRAG_SparseLex", ArmSpec::TextRag),
        ("ZRK3_raw_endmsg_b2.5", ArmSpec::Zrk { bank_idx: 1, b_pre: 2.5, b_dec: 2.5 }),
        ("ZRK3_clean_noend_b2.5", ArmSpec::Zrk { bank_idx: 2, b_pre: 2.5, b_dec: 2.5 }),
        ("ZRK3_raw_endmsg_p2.5_d1.0", ArmSpec::Zrk { bank_idx: 1, b_pre: 2.5, b_dec: 1.0 }),
        ("ZRK3_clean_b1.5", ArmSpec::Zrk { bank_idx: 3, b_pre: 1.5, b_dec: 1.5 }),
        ("ZRK3_clean_b1.0", ArmSpec::Zrk { bank_idx: 3, b_pre: 1.0, b_dec: 1.0 }),
        ("ZRK3_clean_p2.5_d1.0", ArmSpec::Zrk { bank_idx: 3, b_pre: 2.5, b_dec: 1.0 }),
        ("ZRK3_clean_p2.5_d0.5", ArmSpec::Zrk { bank_idx: 3, b_pre: 2.5, b_dec: 0.5 }),
    ];

    let mut accs: Vec<Acc> = (0..arms.len()).map(|_| Acc::default()).collect();
    let mut tw = BufWriter::new(File::create(out_dir.join("stage1b_factorial_traces.jsonl")).unwrap());
    let mut rng = 0x671B_CAFE_2026_1218u64;
    let mut next_u64 = || { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); rng };

    for (ti, task) in tasks.iter().enumerate() {
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
        let cue_toks = ink.encode(&task.cue, false);
        let q_toks = ink.encode(&task.question, false);
        let seed = 600000 + (ti as u64) * 31;
        let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };

        let base_lg = if task.mode == "unrelated_quietness" {
            ink.switch(s_cached).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
            ink.prefill_stage(&u_toks, false, true).unwrap();
            let mut pos = ink.fed();
            for (ci, &ct) in cue_toks.iter().enumerate() {
                ink.eng.set_tokens(pos, &[ct]);
                wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "bc1b");
                pos += 1;
            }
            let lg = ink.eng.logits().to_vec();
            ink.switch(home).unwrap();
            Some(lg)
        } else { None };

        let (sel_docs, abst) = route_sparse_docs(&router, &b0, &cp0, &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);

        let mut order: Vec<usize> = (0..arms.len()).collect();
        for j in (1..order.len()).rev() { let k = (next_u64() as usize) % (j + 1); order.swap(j, k); }

        for &ai in &order {
            let (aname, spec) = arms[ai];
            ink.switch(s_cached).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            let t0 = Instant::now();
            ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
            let _ = route_sparse_docs(&router, &b0, &cp0, &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);

            match spec {
                ArmSpec::TextRag => {
                    let (pages_raw, _, _) = expand_doc_pages(&sel_docs, &cp0, 0.0);
                    let rag_u_toks = if abst || pages_raw.is_empty() {
                        u_toks.clone()
                    } else {
                        let mut ctx = String::from("Reference Notes:\n");
                        for &p in &pages_raw { ctx.push_str(&decode_toks_lossy(&ink.tk, b0.valid_tokens(p))); ctx.push('\n'); }
                        ink.encode(&format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question), true)
                    };
                    ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                }
                ArmSpec::Zrk { bank_idx, b_pre, .. } => {
                    let (zb, cp) = banks[bank_idx];
                    let (pages, biases, pis) = expand_doc_pages(&sel_docs, cp, b_pre);
                    if !abst && !pages.is_empty() { mount_q8(&ink, zb, &pages, &biases, &pis); }
                    ink.prefill_stage(&u_toks, false, true).unwrap();
                }
            }

            let mut pos = ink.fed();
            for (ci, &ct) in cue_toks.iter().enumerate() {
                ink.eng.set_tokens(pos, &[ct]);
                wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "cue1b");
                pos += 1;
            }
            let pms = t0.elapsed().as_secs_f64() * 1e3;

            if let ArmSpec::Zrk { bank_idx, b_pre, b_dec } = spec {
                if !abst && !sel_docs.is_empty() && (b_dec - b_pre).abs() > 1e-6 {
                    let (zb, cp) = banks[bank_idx];
                    let (pages, biases, pis) = expand_doc_pages(&sel_docs, cp, b_dec);
                    mount_q8(&ink, zb, &pages, &biases, &pis);
                }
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
                wait_ok(&ink.eng.step(pos, true, false), "dec1b");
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

            let pass = grade_lb_clean(task, &ans);
            let echo = has_echo_artifact(&ans);
            let kl = base_lg.as_ref().map(|b| kl_div_logits(b, &lg0, softcap)).unwrap_or(0.0);

            let a = &mut accs[ai];
            a.ttft_all.push(ttft_ms); a.e2e_all.push(e2e_ms); a.gen_all.push(n_gen as f64);
            if hit_cap { a.hit_cap += 1; if !pass { a.hit_cap_fail += 1; } }
            if task.mode == "unrelated_quietness" {
                a.unrel_n += 1; if pass { a.unrel_pass += 1; } else { a.misses.push(task.tid.clone()); }
                a.kl_unrel.push(kl);
            } else {
                a.mem_n += 1; if pass { a.mem_pass += 1; } else { a.misses.push(task.tid.clone()); }
                if echo { a.echo_mem += 1; }
                a.ttft_mem.push(ttft_ms); a.e2e_mem.push(e2e_ms); a.gen_mem.push(n_gen as f64);
            }
            writeln!(
                tw,
                "{{\"id\":\"{}\",\"mode\":\"{}\",\"arm\":\"{aname}\",\"pass\":{pass},\"echo\":{echo},\"hit_cap\":{hit_cap},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft_ms:.2},\"e2e_ms\":{e2e_ms:.2},\"kl\":{kl:.6},\"pred\":\"{}\"}}",
                json_esc(&task.tid), json_esc(&task.mode), json_esc(&ans)
            ).unwrap();
        }
        if (ti + 1) % 20 == 0 || ti + 1 == tasks.len() {
            eprintln!("[Stage 1B Progress] {}/{} tasks ({:.1}s)", ti + 1, tasks.len(), t_start.elapsed().as_secs_f64());
        }
    }
    tw.flush().unwrap();

    eprintln!("\n==================== H-M6g STAGE 1B 2x2 FRAMING + SWEET-SPOT SUMMARY ====================");
    eprintln!("{:<27} | {:>6} | {:>6} | {:>7} | {:>5} | {:>7} | {:>8} | {:>8} | {:>8}",
              "Arm", "MEM60", "Unrel", "Echo60", "Cap", "GenTok", "TTFT_ms", "E2E_ms", "OOD_KL");
    let mut arm_js = Vec::new();
    for (ai, (aname, _)) in arms.iter().enumerate() {
        let a = &accs[ai];
        let misses_s = a.misses.iter().map(|m| format!("\"{m}\"")).collect::<Vec<_>>().join(", ");
        eprintln!(
            "{:<27} | {:>2}/{:<3} | {:>2}/{:<3} | {:>2}/60   | {:>2}/80 | {:>7.1} | {:>8.2} | {:>8.2} | {:>8.6}",
            aname, a.mem_pass, a.mem_n, a.unrel_pass, a.unrel_n, a.echo_mem, a.hit_cap,
            mean(&a.gen_all), mean(&a.ttft_all), mean(&a.e2e_all), mean(&a.kl_unrel)
        );
        arm_js.push(format!(
            "    \"{aname}\": {{\"mem_pass\": {}, \"mem_n\": {}, \"unrel_pass\": {}, \"unrel_n\": {}, \"echo_mem\": {}, \"hit_cap\": {}, \"hit_cap_fail\": {}, \"mean_gen_toks_all\": {:.2}, \"mean_gen_toks_mem\": {:.2}, \"ttft_all_ms\": {:.2}, \"ttft_mem_ms\": {:.2}, \"e2e_all_ms\": {:.2}, \"e2e_mem_ms\": {:.2}, \"ood_kl_mean\": {:.6}, \"misses\": [{misses_s}]}}",
            a.mem_pass, a.mem_n, a.unrel_pass, a.unrel_n, a.echo_mem, a.hit_cap, a.hit_cap_fail,
            mean(&a.gen_all), mean(&a.gen_mem), mean(&a.ttft_all), mean(&a.ttft_mem),
            mean(&a.e2e_all), mean(&a.e2e_mem), mean(&a.kl_unrel)
        ));
    }
    let model_name = Path::new(&model_path).file_name().and_then(|s| s.to_str()).unwrap_or("Inkling-2-Mini-Q4_K_M.gguf");
    let receipt = format!(
        "{{\n  \"experiment\": \"H_M6g_Stage1B_2x2_Framing_and_DecodeBias_SweetSpot\",\n  \"model\": \"{model_name}\",\n  \"cost_usd\": 0.0,\n  \"elapsed_s\": {:.1},\n  \"compile_s\": {{\"raw_noend\": {s0:.2}, \"raw_endmsg\": {s1:.2}, \"clean_noend\": {s2:.2}, \"clean_endmsg\": {s3:.2}}},\n  \"arms\": {{\n{}\n  }}\n}}\n",
        t_start.elapsed().as_secs_f64(),
        arm_js.join(",\n")
    );
    let rpath = out_dir.join("stage1b_factorial_receipt.json");
    fs::write(&rpath, &receipt).unwrap();
    eprintln!("Saved Stage 1B receipt -> {}", rpath.display());
}
