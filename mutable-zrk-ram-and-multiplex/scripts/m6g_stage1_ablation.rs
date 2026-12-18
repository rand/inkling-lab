//! H-M6g Stage 1: First-Principles Mechanistic Ablation for ZRK3 Post-Answer EOS Echoing
//! on Apple M5 Max Metal 4 (`Inkling-2-Mini-Q4_K_M`, `$0` local).
//!
//! Isolates 4 orthogonal physics levers on 100% matched `SparseLex` routing (`eff_lex_thr_lb = 39.40`,
//! identical warm `CachedSysPrefix` with 0.0e0 start/end parity, identical `Sampler(0.6, 40, 0.95)`,
//! randomized 11-arm ABAB order per task, `decode_256`):
//!   0: `TextRAG_SparseLex`        (raw text reference bar, b = 0)
//!   1: `ZRK3_raw_b2.5`            (current baseline: raw [Source:...] chunk, b = +2.5 prefill & decode)
//!   2: `ZRK3_raw_b1.5`            (static b = +1.5)
//!   3: `ZRK3_raw_b1.0`            (static b = +1.0)
//!   4: `ZRK3_raw_b0.5`            (static b = +0.5)
//!   5: `ZRK3_raw_b0.0`            (pure native attention parity b = 0.0)
//!   6: `ZRK3_raw_p2.5_d0.0`       (prefill b = +2.5, drop to b = 0.0 for decode)
//!   7: `ZRK3_raw_p2.5_unmount`    (prefill b = +2.5, unmount pages before decode)
//!   8: `ZRK3_raw_b2.5_rho0.35`    (prefill b = +2.5 unclamped, decode clamped rho_max = 0.35)
//!   9: `ZRK3_clean_b2.5`          (clean frame: no [Source:...] header + trailing <|end_message|>, b = +2.5)
//!  10: `ZRK3_clean_b0.0`          (clean frame + pure native parity b = 0.0; completes 2x2 factorial)

use inkling::api::{Inkling, LoadCfg, SessionId};
use inkling::loopsynapse::{parse_json, JsonVal};
use inkling::membank::COMBINE_MODE_LSE;
use inkling::metal::wait_ok;
use inkling::router_v2::{
    decode_toks_lossy, HybridRouterV2, TemporalMode, Zrk3Readable,
};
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
// Exact H-M5b val-calibrated abstention threshold verified in m6f_v53_8arm_symmetric_8arm_q4km_receipt.json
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
    target_chunk_id: i32,
    question: String,
    cue: String,
    accept_groups: Vec<Vec<String>>,
    forbid_any: Vec<String>,
}

fn j_str(o: &HashMap<String, JsonVal>, k: &str) -> String {
    o.get(k).map(|v| v.as_str().to_string()).unwrap_or_default()
}
fn j_i64(o: &HashMap<String, JsonVal>, k: &str) -> i64 {
    o.get(k).map(|v| v.as_f64().round() as i64).unwrap_or(0)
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

fn load_lb_tasks_jsonl(path: &Path) -> Vec<LbTask> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let v = parse_json(l).unwrap();
            let o = v.as_obj();
            let ag = o["accept_groups"]
                .as_arr()
                .iter()
                .map(|g| g.as_arr().iter().map(|kw| kw.as_str().to_ascii_lowercase()).collect())
                .collect();
            let fa = o["forbid_any"]
                .as_arr()
                .iter()
                .map(|kw| kw.as_str().to_ascii_lowercase())
                .collect();
            LbTask {
                tid: j_str(o, "id"),
                mode: j_str(o, "mode"),
                target_chunk_id: j_i64(o, "target_chunk_id") as i32,
                question: j_str(o, "question"),
                cue: j_str(o, "cue"),
                accept_groups: ag,
                forbid_any: fa,
            }
        })
        .collect()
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

fn run_adversarial_grader_selftest(tasks: &[LbTask]) {
    let (mut empty_pass, mut idk_pass, mut cue_pass) = (0, 0, 0);
    for t in tasks {
        if grade_lb_clean(t, "").0 { empty_pass += 1; }
        if grade_lb_clean(t, "I do not know.").0 { idk_pass += 1; }
        if grade_lb_clean(t, &t.cue).0 { cue_pass += 1; }
    }
    assert_eq!(empty_pass, 0);
    assert_eq!(idk_pass, 0);
    assert_eq!(cue_pass, 0);
    eprintln!("[Stage 0 Grader Self-Test] PASS: empty=0/80, idk=0/80, cue_only=0/80");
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

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn has_echo_artifact(ans: &str) -> bool {
    let lo = ans.to_ascii_lowercase();
    lo.contains("[source:") || lo.contains("source:") || lo.contains("phlo/docs/") || lo.contains("phlo/scratch/")
}

fn mount_q8(ink: &Inkling, zb: &LiveZrk3Bank, pids: &[usize], biases: &[f32], pis: &[f32], rho_max: f32) -> f64 {
    let t0 = Instant::now();
    let mut mb = ink.eng.membank.borrow_mut();
    let m = mb.as_mut().unwrap();
    m.bind_q8_bank(zb.metal_buf.clone(), ZRK3_PAGE_BYTES);
    m.combine_mode = COMBINE_MODE_LSE;
    m.rho_max = rho_max;
    m.slot_mask = SLOT_MASK_ALL;
    let vt: Vec<u32> = pids.iter().map(|&p| zb.metas[p].n_toks).collect();
    m.mount_q8_pages(pids, &vt, biases, pis);
    t0.elapsed().as_secs_f64() * 1e9
}

fn route_sparse_docs(
    router: &HybridRouterV2,
    bank: &LiveZrk3Bank,
    chunk_pages: &HashMap<usize, Vec<usize>>,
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
    for p in 0..n {
        if !amask[p] { continue; }
        let ls = lex_scores[p];
        let did = bank.metas[p].doc_id;
        doc_lex.entry(did).and_modify(|m| if ls > *m { *m = ls; }).or_insert(ls);
    }
    let mut docs: Vec<(u32, f32)> = doc_lex.into_iter().collect();
    docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_lex = docs.first().map(|x| x.1).unwrap_or(0.0);
    if docs.is_empty() || top_lex < abst_thr {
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

fn expand_doc_pages(
    sel_docs: &[(u32, f32)],
    chunk_pages: &HashMap<usize, Vec<usize>>,
    b0: f32,
) -> (Vec<usize>, Vec<f32>, Vec<f32>) {
    let (mut pages, mut biases, mut pis) = (Vec::new(), Vec::new(), Vec::new());
    for &(did, pi_d) in sel_docs {
        let doc_bias = b0 + pi_d.max(1e-10).ln();
        if let Some(dpids) = chunk_pages.get(&(did as usize)) {
            let per_p_pi = pi_d / (dpids.len().max(1) as f32);
            for &pid in dpids {
                if pages.len() >= MAX_MOUNT_PAGES { break; }
                pages.push(pid);
                biases.push(doc_bias);
                pis.push(per_p_pi);
            }
        }
    }
    (pages, biases, pis)
}

fn compile_bank(
    ink: &mut Inkling,
    home: SessionId,
    chunks: &[LbChunk],
    clean_frame: bool,
) -> (LiveZrk3Bank, HashMap<usize, Vec<usize>>, f64) {
    let t0 = Instant::now();
    let mut bank = LiveZrk3Bank::new(&ink.eng, 512);
    let mut chunk_pages: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut precompiled_v2: Vec<(usize, Vec<([u32; ZRK3_PAGE_TOKS], Zrk3PageMeta, Vec<u8>)>)> = Vec::new();
    for ch in chunks {
        let doc_str = if clean_frame {
            format!("<|begin_of_text|>{}\n<|end_message|>", ch.text)
        } else {
            format!("<|begin_of_text|>[Source: {} | {}]\n{}\n", ch.source, ch.slug, ch.text)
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

#[derive(Clone, Copy)]
enum ArmKind {
    TextRag,
    ZrkStatic { clean: bool, b0: f32 },
    ZrkPrefillDecode { clean: bool, b_pre: f32, b_dec: f32 },
    ZrkPrefillOnly { clean: bool, b_pre: f32 },
    ZrkRhoDecode { clean: bool, b_pre: f32, rho_dec: f32 },
}

#[derive(Default)]
struct ArmAcc {
    mem_pass: usize,
    mem_n: usize,
    unrel_pass: usize,
    unrel_n: usize,
    echo_mem: usize,
    echo_all: usize,
    hit_cap: usize,
    hit_cap_fail: usize,
    ttfts_all: Vec<f64>,
    ttfts_mem: Vec<f64>,
    e2es_all: Vec<f64>,
    e2es_mem: Vec<f64>,
    gens_all: Vec<f64>,
    gens_mem: Vec<f64>,
    kls_unrel: Vec<f64>,
}

fn main() {
    let t_start = Instant::now();
    let model_path = env_or("PHLO_MODEL_PATH", "./models/Inkling-2-Mini-Q4_K_M.gguf");
    let scratch_dir = env_or("PHLO_SCRATCH_DIR", ".");
    let base = PathBuf::from(&scratch_dir);
    let m5a_dir = base.join("track_m5a_memengine_v2");
    let out_dir = PathBuf::from(env_or("PHLO_OUT_DIR", &format!("{scratch_dir}/track_m6g_zrk3_eos_ifeval")));
    fs::create_dir_all(&out_dir).unwrap();

    let chunks = load_lb_chunks(&m5a_dir.join("livingbench_phlo_corpus.tsv"));
    let tasks = load_lb_tasks_jsonl(&m5a_dir.join("livingbench_phlo_eval.jsonl"));
    run_adversarial_grader_selftest(&tasks);

    let cfg = LoadCfg { model: model_path.clone().into(), dspark: None, ctx: 4096, policy: "3L".into() };
    let (mut ink, _) = Inkling::load(&cfg).unwrap();
    ink.set_loops(3);
    let home = ink.current();
    let softcap = ink.eng.softcap;
    let eos_id = ink.eos();
    let end_msg_id = ink.special("<|end_message|>").unwrap();
    ink.eng.init_membank_q8(32, 8);

    // 1. Compile both raw-header and clean-frame ZRK3 banks
    let (bank_raw, cp_raw, t_comp_raw) = compile_bank(&mut ink, home, &chunks, false);
    let (bank_clean, cp_clean, t_comp_clean) = compile_bank(&mut ink, home, &chunks, true);
    eprintln!(
        "[Compile] bank_raw: {} pages in {:.2}s | bank_clean: {} pages in {:.2}s",
        bank_raw.n_pages, t_comp_raw, bank_clean.n_pages, t_comp_clean
    );

    // Build sparse-only router on bank_raw (identical to m6f_unified_8arm_bench.rs!)
    let mut router = HybridRouterV2::build(&bank_raw, &ink.tk, false, false, false, 4, 1.0, false);
    for ch in &chunks {
        if ch.situation_keys.is_empty() { continue; }
        if let Some(tpids) = cp_raw.get(&ch.chunk_id) {
            for sk in &ch.situation_keys {
                let stoks = ink.encode(&format!("<|begin_of_text|>{sk}"), true);
                for &tp in tpids {
                    router.sparse.add_situation_text(tp, sk, &stoks[1..]);
                }
            }
        }
    }

    // 2. Build warm CachedSysPrefix session & assert 0.0e0 parity
    let lb_sys_str = format!("<|begin_of_text|><|message_system|><|content_text|>{LB_SYS_PROMPT}<|end_message|><|message_user|><|content_text|>");
    let lb_sys_toks = ink.encode(&lb_sys_str, true);
    let s_cached = ink.new_session(4096).unwrap();
    ink.switch(s_cached).unwrap();
    ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
    ink.prefill_stage(&lb_sys_toks, false, true).unwrap();
    let lb_sys_len = ink.fed();
    let lb_sys_cs = ink.eng.snapshot_cs();
    ink.switch(home).unwrap();

    // Parity verification against cold session
    {
        let u0 = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", tasks[0].question), true);
        let mut full0 = lb_sys_toks.clone();
        full0.extend_from_slice(&u0);
        let sc = ink.new_session(4096).unwrap();
        ink.switch(sc).unwrap();
        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
        ink.prefill(&full0).unwrap();
        let lg_cold = ink.eng.logits().to_vec();
        ink.switch(home).unwrap();
        ink.drop_session(sc).unwrap();

        ink.switch(s_cached).unwrap();
        ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();
        ink.prefill_stage(&u0, false, true).unwrap();
        let lg_warm = ink.eng.logits().to_vec();
        ink.switch(home).unwrap();
        let diff = lg_cold.iter().zip(lg_warm.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("[Stage 0 Warm Prefix Parity] max_abs_diff={diff:.1e}");
        assert_eq!(diff, 0.0, "Warm prefix parity failed!");
    }

    let arms: Vec<(&str, ArmKind)> = vec![
        ("TextRAG_SparseLex", ArmKind::TextRag),
        ("ZRK3_raw_b2.5", ArmKind::ZrkStatic { clean: false, b0: 2.5 }),
        ("ZRK3_raw_b1.5", ArmKind::ZrkStatic { clean: false, b0: 1.5 }),
        ("ZRK3_raw_b1.0", ArmKind::ZrkStatic { clean: false, b0: 1.0 }),
        ("ZRK3_raw_b0.5", ArmKind::ZrkStatic { clean: false, b0: 0.5 }),
        ("ZRK3_raw_b0.0", ArmKind::ZrkStatic { clean: false, b0: 0.0 }),
        ("ZRK3_raw_p2.5_d0.0", ArmKind::ZrkPrefillDecode { clean: false, b_pre: 2.5, b_dec: 0.0 }),
        ("ZRK3_raw_p2.5_unmount", ArmKind::ZrkPrefillOnly { clean: false, b_pre: 2.5 }),
        ("ZRK3_raw_b2.5_rho0.35", ArmKind::ZrkRhoDecode { clean: false, b_pre: 2.5, rho_dec: 0.35 }),
        ("ZRK3_clean_b2.5", ArmKind::ZrkStatic { clean: true, b0: 2.5 }),
        ("ZRK3_clean_b0.0", ArmKind::ZrkStatic { clean: true, b0: 0.0 }),
    ];

    let mut accs: Vec<ArmAcc> = (0..arms.len()).map(|_| ArmAcc::default()).collect();
    let traces_path = out_dir.join("stage1_ablation_traces.jsonl");
    let mut trace_w = BufWriter::new(File::create(&traces_path).unwrap());

    let mut rng = 0x6D67_AB1A_2026_1218u64;
    let mut next_u64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    for (ti, task) in tasks.iter().enumerate() {
        let u_toks = ink.encode(&format!("{}<|end_message|><|message_model|><|content_text|>", task.question), true);
        let cue_toks = ink.encode(&task.cue, false);
        let q_toks = ink.encode(&task.question, false);
        let seed = 600000 + (ti as u64) * 31;
        let temporal = if task.mode == "bitemporal_audit" { TemporalMode::HistoricalAudit } else { TemporalMode::CurrentTruth };

        // Base_NoMem logits for exact KL on unrelated_quietness
        let base_lg = if task.mode == "unrelated_quietness" {
            ink.switch(s_cached).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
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
        } else {
            None
        };

        // Exact identical sparse routing decision shared across ALL 11 arms!
        let (sel_docs, abst, _lx_us) = route_sparse_docs(&router, &bank_raw, &cp_raw, &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);

        // Randomized 11-arm ABAB order per task
        let mut order: Vec<usize> = (0..arms.len()).collect();
        for idx_sh in (1..order.len()).rev() {
            let j = (next_u64() as usize) % (idx_sh + 1);
            order.swap(idx_sh, j);
        }

        for &ai in &order {
            let (aname, akind) = arms[ai];
            ink.switch(s_cached).unwrap();
            ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
            let t0 = Instant::now();
            ink.rewind_to_cs(lb_sys_len, &lb_sys_cs).unwrap();

            // Re-run sparse routing inside t0 for exact wall-clock symmetry!
            let (_s_docs_timed, _abst_t, _lx_t) = route_sparse_docs(&router, &bank_raw, &cp_raw, &task.question, &q_toks, temporal, EFF_LEX_THR_LB_VAL_CAL);

            match akind {
                ArmKind::TextRag => {
                    let (pages_raw, _, _) = expand_doc_pages(&sel_docs, &cp_raw, 0.0);
                    let rag_u_toks = if abst || pages_raw.is_empty() {
                        u_toks.clone()
                    } else {
                        let mut ctx = String::from("Reference Notes:\n");
                        for &p in &pages_raw {
                            ctx.push_str(&decode_toks_lossy(&ink.tk, bank_raw.valid_tokens(p)));
                            ctx.push('\n');
                        }
                        let rag_u_str = format!("{ctx}\nQuestion: {}<|end_message|><|message_model|><|content_text|>", task.question);
                        ink.encode(&rag_u_str, true)
                    };
                    ink.prefill_stage(&rag_u_toks, false, true).unwrap();
                }
                ArmKind::ZrkStatic { clean, b0 }
                | ArmKind::ZrkPrefillDecode { clean, b_pre: b0, .. }
                | ArmKind::ZrkPrefillOnly { clean, b_pre: b0 }
                | ArmKind::ZrkRhoDecode { clean, b_pre: b0, .. } => {
                    let (zb, cp) = if clean { (&bank_clean, &cp_clean) } else { (&bank_raw, &cp_raw) };
                    let (pages, biases, pis) = expand_doc_pages(&sel_docs, cp, b0);
                    if !abst && !pages.is_empty() {
                        let _ = mount_q8(&ink, zb, &pages, &biases, &pis, 0.0);
                    }
                    ink.prefill_stage(&u_toks, false, true).unwrap();
                }
            }

            let mut pos = ink.fed();
            for (ci, &ct) in cue_toks.iter().enumerate() {
                ink.eng.set_tokens(pos, &[ct]);
                wait_ok(&ink.eng.step(pos, ci + 1 == cue_toks.len(), false), "cue");
                pos += 1;
            }
            let pms = t0.elapsed().as_secs_f64() * 1e3;

            // Transition hook right at prefill -> decode boundary
            if !abst && !sel_docs.is_empty() {
                match akind {
                    ArmKind::ZrkPrefillDecode { clean, b_dec, .. } => {
                        let (zb, cp) = if clean { (&bank_clean, &cp_clean) } else { (&bank_raw, &cp_raw) };
                        let (pages, biases, pis) = expand_doc_pages(&sel_docs, cp, b_dec);
                        let _ = mount_q8(&ink, zb, &pages, &biases, &pis, 0.0);
                    }
                    ArmKind::ZrkPrefillOnly { .. } => {
                        ink.eng.membank.borrow_mut().as_mut().unwrap().clear();
                    }
                    ArmKind::ZrkRhoDecode { rho_dec, .. } => {
                        ink.eng.membank.borrow_mut().as_mut().unwrap().rho_max = rho_dec;
                    }
                    _ => {}
                }
            }

            // Decode up to 256 tokens with exact Sampler(0.6, 40, 0.95)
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
                wait_ok(&ink.eng.step(pos, true, false), "dec");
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

            let (pass, _, _) = grade_lb_clean(task, &ans);
            let echo = has_echo_artifact(&ans);
            let kl = base_lg.as_ref().map(|b| kl_div_logits(b, &lg0, softcap)).unwrap_or(0.0);

            let acc = &mut accs[ai];
            acc.ttfts_all.push(ttft_ms);
            acc.e2es_all.push(e2e_ms);
            acc.gens_all.push(n_gen as f64);
            if echo { acc.echo_all += 1; }
            if hit_cap {
                acc.hit_cap += 1;
                if !pass { acc.hit_cap_fail += 1; }
            }
            if task.mode == "unrelated_quietness" {
                acc.unrel_n += 1;
                if pass { acc.unrel_pass += 1; }
                acc.kls_unrel.push(kl);
            } else {
                acc.mem_n += 1;
                if pass { acc.mem_pass += 1; }
                if echo { acc.echo_mem += 1; }
                acc.ttfts_mem.push(ttft_ms);
                acc.e2es_mem.push(e2e_ms);
                acc.gens_mem.push(n_gen as f64);
            }

            writeln!(
                trace_w,
                "{{\"id\":\"{}\",\"mode\":\"{}\",\"arm\":\"{aname}\",\"pass\":{pass},\"echo\":{echo},\"hit_cap\":{hit_cap},\"gen_toks\":{n_gen},\"ttft_ms\":{ttft_ms:.2},\"e2e_ms\":{e2e_ms:.2},\"kl\":{kl:.6},\"pred\":\"{}\"}}",
                json_esc(&task.tid), json_esc(&task.mode), json_esc(&ans)
            ).unwrap();
        }
        if (ti + 1) % 20 == 0 || ti + 1 == tasks.len() {
            eprintln!("[Progress] {}/{} tasks done ({:.1}s)", ti + 1, tasks.len(), t_start.elapsed().as_secs_f64());
        }
    }
    trace_w.flush().unwrap();

    eprintln!("\n==================== H-M6g STAGE 1 ABLATION SUMMARY ====================");
    eprintln!("{:<24} | {:>6} | {:>6} | {:>7} | {:>5} | {:>7} | {:>8} | {:>8} | {:>8}",
              "Arm", "MEM60", "Unrel", "Echo60", "Cap", "GenTok", "TTFT_ms", "E2E_ms", "OOD_KL");
    let mut arm_jsons = Vec::new();
    for (ai, (aname, _)) in arms.iter().enumerate() {
        let a = &accs[ai];
        eprintln!(
            "{:<24} | {:>2}/{:<3} | {:>2}/{:<3} | {:>2}/60   | {:>2}/80 | {:>7.1} | {:>8.2} | {:>8.2} | {:>8.6}",
            aname, a.mem_pass, a.mem_n, a.unrel_pass, a.unrel_n, a.echo_mem, a.hit_cap,
            mean(&a.gens_all), mean(&a.ttfts_all), mean(&a.e2es_all), mean(&a.kls_unrel)
        );
        arm_jsons.push(format!(
            "    \"{aname}\": {{\"mem_pass\": {}, \"mem_n\": {}, \"unrel_pass\": {}, \"unrel_n\": {}, \"echo_mem\": {}, \"echo_all\": {}, \"hit_cap\": {}, \"hit_cap_fail\": {}, \"mean_gen_toks_all\": {:.2}, \"mean_gen_toks_mem\": {:.2}, \"ttft_all_ms\": {:.2}, \"ttft_mem_ms\": {:.2}, \"e2e_all_ms\": {:.2}, \"e2e_mem_ms\": {:.2}, \"ood_kl_mean\": {:.6}}}",
            a.mem_pass, a.mem_n, a.unrel_pass, a.unrel_n, a.echo_mem, a.echo_all, a.hit_cap, a.hit_cap_fail,
            mean(&a.gens_all), mean(&a.gens_mem), mean(&a.ttfts_all), mean(&a.ttfts_mem),
            mean(&a.e2es_all), mean(&a.e2es_mem), mean(&a.kls_unrel)
        ));
    }

    let model_name = Path::new(&model_path).file_name().and_then(|s| s.to_str()).unwrap_or("Inkling-2-Mini-Q4_K_M.gguf");
    let receipt = format!(
        "{{\n  \"experiment\": \"H_M6g_Stage1_ZRK3_EOS_Echo_Ablation\",\n  \"model\": \"{model_name}\",\n  \"cost_usd\": 0.0,\n  \"elapsed_s\": {:.1},\n  \"eff_lex_thr_lb\": {EFF_LEX_THR_LB_VAL_CAL:.2},\n  \"compile_raw_s\": {t_comp_raw:.2},\n  \"compile_clean_s\": {t_comp_clean:.2},\n  \"arms\": {{\n{}\n  }}\n}}\n",
        t_start.elapsed().as_secs_f64(),
        arm_jsons.join(",\n")
    );
    let rec_path = out_dir.join("stage1_ablation_receipt.json");
    fs::write(&rec_path, &receipt).unwrap();
    eprintln!("Saved Stage 1 receipt -> {}", rec_path.display());
}
