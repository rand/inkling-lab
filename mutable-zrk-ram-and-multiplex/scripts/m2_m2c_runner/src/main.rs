//! Wave 1 Runner: H-M2 (Mutable 32K .zrk Neural RAM, 300 Edits, 3 Clocks, Localization)
//!               + H-M2C (2x Pass-1 Sharing + True Shared-Byte U^3=I 3-World Multiplexing)
//! Runs locally on manifold M5 Max ($0) via patched erisinky_t3 (0.0e0 wiring/roundtrip verified).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Instant;

use inkling::api::{Inkling, LoadCfg, SessionId};

const HD: usize = 128;
const NKV: usize = 8;
const NFULL: usize = 8;

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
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

fn log_softmax_at(logits: &[f32], softcap: f32, tid: usize) -> f64 {
    let cap = |x: f32| -> f64 {
        let xf = x as f64;
        if softcap > 0.0 {
            let sc = softcap as f64;
            sc * (xf / sc).tanh()
        } else {
            xf
        }
    };
    let mut max_v = f64::NEG_INFINITY;
    for &v in logits {
        let c = cap(v);
        if c > max_v { max_v = c; }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += (cap(v) - max_v).exp();
    }
    cap(logits[tid]) - max_v - sum_exp.ln()
}

fn score_cands(logits: &[f32], softcap: f32, cands: &[u32], old_id: u32, new_id: u32) -> (u32, f64, f64, f64) {
    let mut best_id = cands[0];
    let mut best_v = f32::NEG_INFINITY;
    for &cid in cands {
        let v = logits[cid as usize];
        if v > best_v { best_v = v; best_id = cid; }
    }
    let lpo = log_softmax_at(logits, softcap, old_id as usize);
    let lpn = log_softmax_at(logits, softcap, new_id as usize);
    (best_id, lpo, lpn, lpn - lpo)
}

fn eval_ext_logits(ink: &mut Inkling, base_sid: SessionId, ctx: usize, doc_len: usize, q_toks: &[u32]) -> Vec<f32> {
    let work = ink.fork_session(base_sid, ctx).expect("fork");
    ink.switch(work).expect("switch");
    ink.set_external_zero_swa(work, doc_len, None).expect("zero_swa");
    let lg = ink.prefill_and_logits(q_toks).expect("prefill_and_logits");
    ink.eng.swa_floor.set(0); // CRITICAL: always restore SWA floor before next doc prefill!
    ink.switch(base_sid).expect("switch back");
    ink.drop_session(work).expect("drop");
    lg
}

// Deterministic SplitMix64 PRNG -> Box-Muller normals -> Gram-Schmidt Haar orthogonal P in O(128)
struct Rng64(u64);
impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn matmul_128(a: &[f64; HD * HD], b: &[f64; HD * HD]) -> [f64; HD * HD] {
    let mut c = [0.0f64; HD * HD];
    for i in 0..HD {
        for k in 0..HD {
            let aik = a[i * HD + k];
            for j in 0..HD {
                c[i * HD + j] += aik * b[k * HD + j];
            }
        }
    }
    c
}

fn transpose_128(a: &[f64; HD * HD]) -> [f64; HD * HD] {
    let mut t = [0.0f64; HD * HD];
    for i in 0..HD {
        for j in 0..HD {
            t[j * HD + i] = a[i * HD + j];
        }
    }
    t
}

/// Build trace-near-zero cyclic orthogonal U = P * diag(C_3^42, I_2) * P^T in O(128) (U^3 = I, tr(U) = 2).
fn build_trace0_z3_matrix(seed: u64) -> ([f32; HD * HD], [f32; HD * HD]) {
    let mut rng = Rng64(seed);
    let mut p = [0.0f64; HD * HD]; // columns are orthonormal basis vectors
    for j in 0..HD {
        let mut col = [0.0f64; HD];
        for i in 0..HD { col[i] = rng.next_normal(); }
        // Modified Gram-Schmidt (2 passes for machine precision)
        for _ in 0..2 {
            for k in 0..j {
                let mut dot = 0.0;
                for i in 0..HD { dot += col[i] * p[i * HD + k]; }
                for i in 0..HD { col[i] -= dot * p[i * HD + k]; }
            }
        }
        let norm: f64 = col.iter().map(|x| x * x).sum::<f64>().sqrt();
        for i in 0..HD { p[i * HD + j] = col[i] / norm; }
    }
    let mut d = [0.0f64; HD * HD];
    for b in 0..42 {
        let o = b * 3;
        d[(o + 0) * HD + (o + 2)] = 1.0;
        d[(o + 1) * HD + (o + 0)] = 1.0;
        d[(o + 2) * HD + (o + 1)] = 1.0;
    }
    d[126 * HD + 126] = 1.0;
    d[127 * HD + 127] = 1.0;

    let pt = transpose_128(&p);
    let u = matmul_128(&matmul_128(&p, &d), &pt);
    let u2 = matmul_128(&u, &u);
    let u3 = matmul_128(&u2, &u);
    let utu = matmul_128(&transpose_128(&u), &u);

    let mut err_orth = 0.0f64;
    let mut err_cube = 0.0f64;
    let mut tr = 0.0f64;
    for i in 0..HD {
        tr += u[i * HD + i];
        for j in 0..HD {
            let id = if i == j { 1.0 } else { 0.0 };
            err_orth = err_orth.max((utu[i * HD + j] - id).abs());
            err_cube = err_cube.max((u3[i * HD + j] - id).abs());
        }
    }
    assert!(err_orth < 1e-10, "U not orthogonal: {err_orth}");
    assert!(err_cube < 1e-10, "U^3 != I: {err_cube}");
    assert!((tr - 2.0).abs() < 1e-9, "tr(U) = {tr} != 2.0");
    eprintln!("[M2C Invariant] trace0_Z3 U: orth_err={err_orth:.2e}, cube_err={err_cube:.2e}, tr(U)={tr:.4} PASS!");

    let mut uf = [0.0f32; HD * HD];
    let mut u2f = [0.0f32; HD * HD];
    for i in 0..(HD * HD) { uf[i] = u[i] as f32; u2f[i] = u2[i] as f32; }
    (uf, u2f)
}

/// Build naive 120-deg block-diagonal R_120^64 (I + R + R^2 = 0 -> cancellation verification control!).
fn build_r120_matrix() -> ([f32; HD * HD], [f32; HD * HD]) {
    let c = -0.5f32;
    let s = (3.0f32).sqrt() * 0.5;
    let mut u = [0.0f32; HD * HD];
    let mut u2 = [0.0f32; HD * HD];
    for b in 0..64 {
        let o = b * 2;
        u[(o + 0) * HD + (o + 0)] = c;  u[(o + 0) * HD + (o + 1)] = -s;
        u[(o + 1) * HD + (o + 0)] = s;  u[(o + 1) * HD + (o + 1)] = c;
        u2[(o + 0) * HD + (o + 0)] = c; u2[(o + 0) * HD + (o + 1)] = s;
        u2[(o + 1) * HD + (o + 0)] = -s; u2[(o + 1) * HD + (o + 1)] = c;
    }
    (u, u2)
}

#[inline]
fn apply_mat128(mat: &[f32; HD * HD], x: &[f32], out: &mut [f32]) {
    for i in 0..HD {
        let row = &mat[i * HD..(i + 1) * HD];
        let mut s = 0.0f32;
        for j in 0..HD { s += row[j] * x[j]; }
        out[i] = s;
    }
}

/// Calibration-free 3-bit Lloyd-Max per-vector quantize/dequantize (3.0625 b/elem -> 3 banks = 0.57x fp16 bytes!).
fn quantize_dequantize_3bit_lloyd(src: &[f32]) -> Vec<f32> {
    const C: [f32; 8] = [-2.15199, -1.34391, -0.75601, -0.24509, 0.24509, 0.75601, 1.34391, 2.15199];
    const M: [f32; 7] = [-1.74795, -1.04996, -0.50055, 0.0, 0.50055, 1.04996, 1.74795];
    let mut out = vec![0.0f32; src.len()];
    for chunk_i in 0..(src.len() / HD) {
        let sl = &src[chunk_i * HD..(chunk_i + 1) * HD];
        let o = &mut out[chunk_i * HD..(chunk_i + 1) * HD];
        let rms = (sl.iter().map(|&v| v * v).sum::<f32>() / (HD as f32)).sqrt().max(1e-6);
        for j in 0..HD {
            let z = sl[j] / rms;
            let mut k = 0usize;
            while k < 7 && z > M[k] { k += 1; }
            o[j] = C[k] * rms;
        }
    }
    out
}

fn find_subslice(hay: &[u32], needle: &[u32]) -> Option<usize> {
    if needle.is_empty() || needle.len() > hay.len() { return None; }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() { return 0.0; }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path = args.get(1).cloned().or_else(|| std::env::var("PHLO_MODEL_PATH").ok()).unwrap_or_else(|| "./models/Inkling-2-Mini-Q4_K_M.gguf".to_string());
    let h_a3_tsv = args.get(2).cloned().or_else(|| std::env::var("PHLO_HA3_TSV").ok()).unwrap_or_else(|| "./track3a_ceiling/track3a_pairs_40.tsv".to_string());
    let data_dir = args.get(3).cloned().or_else(|| std::env::var("PHLO_M2_DATA_DIR").ok()).unwrap_or_else(|| "./track3b_m2_m2c".to_string());
    let model_path = model_path.as_str();
    let h_a3_tsv = h_a3_tsv.as_str();
    let data_dir = data_dir.as_str();
    let mode = args.get(4).map(String::as_str).unwrap_or("all");

    let t_start = Instant::now();
    // Use ctx=35840 so the 32,768-tok document + query fits cleanly in one session!
    let ctx_small = 4096usize;
    let ctx_32k = 35840usize;
    let cfg = LoadCfg {
        model: model_path.into(),
        dspark: None,
        ctx: ctx_32k,
        policy: "3L".into(),
    };
    let (mut ink, info) = Inkling::load(&cfg).expect("load Inkling-2-Mini");
    let home = ink.current();
    ink.set_loops(3);
    assert_eq!(ink.loops(), 3);
    let softcap = ink.eng.softcap;
    eprintln!("[M2+M2C] Loaded Inkling-2-Mini (loops={}, slots={})", info.loops, ink.eng.slot_kind.len());

    let zones = ["Red", "Blue", "Green", "Gold", "Gray", "Brown", "Black", "White"];
    let stations = ["North", "South", "East", "West", "Port", "Gate", "Core", "Base"];
    let mut zone_id: HashMap<String, u32> = HashMap::new();
    let mut station_id: HashMap<String, u32> = HashMap::new();
    for z in zones {
        let t = ink.encode(z, false);
        assert_eq!(t.len(), 1);
        zone_id.insert(z.to_string(), t[0]);
    }
    for s in stations {
        let t = ink.encode(s, false);
        assert_eq!(t.len(), 1);
        station_id.insert(s.to_string(), t[0]);
    }
    let zone_cands: Vec<u32> = zones.iter().map(|z| zone_id[*z]).collect();
    let station_cands: Vec<u32> = stations.iter().map(|s| station_id[*s]).collect();
    let sys_prefix = "<|begin_of_text|><|message_system|><|content_text|>You are a precise assistant. Answer with a single word.<|end_message|><|message_user|><|content_text|>";
    let sys_toks = ink.encode(sys_prefix, true);

    // Step 0: Verify f16 <-> f32 read/write roundtrip is bit-exact (0.0e0 logit diff!)
    {
        let probe_toks = ink.encode(&format!("{sys_prefix}Zone Red routes to North."), true);
        let sp = ink.new_session(ctx_small).unwrap();
        ink.switch(sp).unwrap();
        ink.prefill(&probe_toks).unwrap();
        let q = ink.encode("\nQuestion: Which zone?<|end_message|><|message_model|><|content_text|>", true);
        let lg0 = eval_ext_logits(&mut ink, sp, ctx_small, probe_toks.len(), &q);
        let dump = ink.read_global_kv_f32(sp, 0, probe_toks.len()).unwrap();
        ink.write_global_kv_f32(sp, 0, probe_toks.len(), &dump).unwrap();
        let lg1 = eval_ext_logits(&mut ink, sp, ctx_small, probe_toks.len(), &q);
        let max_d = lg0.iter().zip(lg1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(max_d, 0.0, "INVALID_NOOP: fp16 roundtrip drifted {max_d}");
        eprintln!("[Step 0 Gate] fp16 read/write unified-memory roundtrip max_diff={max_d:.1e} PASS!");
        ink.switch(home).unwrap();
        ink.drop_session(sp).unwrap();
    }

    let (u_z3, u2_z3) = build_trace0_z3_matrix(20261216);
    let (u_r120, u2_r120) = build_r120_matrix();

    // Load H-A3 40 pairs for Part 1 (2x Pass-Sharing) and Part 2 (K/V & Stage Localization)
    struct PairRow { id: String, cond: String, doc_old: String, doc_new: String, q_dir: String, z_old: String, z_new: String, q_ded: String, s_old: String, s_new: String, q_nbr: String, s_nbr: String }
    let mut pairs: Vec<PairRow> = Vec::new();
    for line in BufReader::new(File::open(h_a3_tsv).unwrap()).lines() {
        let l = line.unwrap();
        if l.trim().is_empty() { continue; }
        let p: Vec<&str> = l.split('\t').collect();
        pairs.push(PairRow {
            id: p[0].into(), cond: p[1].into(), doc_old: unescape_tsv(p[2]), doc_new: unescape_tsv(p[3]),
            q_dir: unescape_tsv(p[4]), z_old: p[5].into(), z_new: p[6].into(),
            q_ded: unescape_tsv(p[7]), s_old: p[8].into(), s_new: p[9].into(),
            q_nbr: unescape_tsv(p[10]), s_nbr: p[11].into(),
        });
    }

    // =========================================================================
    // PART 1: H-M2C 2x Global Pass-Sharing (joint_all_to_p0 / p1 / p2) on ALL 40 pairs
    // =========================================================================
    if mode == "all" || mode == "part1" {
        eprintln!("\n=== [Part 1: H-M2C] Simultaneous 2x Global Pass-Sharing (8->4 slots) on {} pairs ===", pairs.len());
        let mut p1_lines: Vec<String> = Vec::new();
        for (pi, pr) in pairs.iter().enumerate() {
            let mut d_toks = sys_toks.clone();
            d_toks.extend_from_slice(&ink.encode(&pr.doc_old, false));
            let dlen = d_toks.len();
            let sb = ink.new_session(ctx_small).unwrap();
            ink.switch(sb).unwrap();
            ink.prefill(&d_toks).unwrap();

            let qd = ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", pr.q_dir), true);
            let qq = ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", pr.q_ded), true);
            let qn = ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", pr.q_nbr), true);
            let gd = zone_id[&pr.z_old];
            let gq = station_id[&pr.s_old];
            let gn = station_id[&pr.s_nbr];

            // Baseline full 8-slot
            let mut configs: Vec<(&str, Option<(usize, usize)>)> = vec![("full_8slot", None)];
            for sk in [4usize, 0usize] {
                configs.push((if sk == 4 { "joint_p0_sk4" } else { "joint_p0_sk0" }, Some((0, sk))));
                configs.push((if sk == 4 { "joint_p1_sk4" } else { "joint_p1_sk0" }, Some((1, sk))));
                configs.push((if sk == 4 { "joint_p2_sk4" } else { "joint_p2_sk0" }, Some((2, sk))));
            }
            for (cname, cfg_opt) in configs {
                let sw = ink.fork_session(sb, ctx_small).unwrap();
                if let Some((donor, sk)) = cfg_opt {
                    for rec in 0..3usize {
                        if rec != donor {
                            ink.remap_pass_global_kv(sw, donor, rec, sk, dlen).unwrap();
                        }
                    }
                }
                let (pd, lpd, _, _) = score_cands(&eval_ext_logits(&mut ink, sw, ctx_small, dlen, &qd), softcap, &zone_cands, gd, gd);
                let (pq, lpq, _, _) = score_cands(&eval_ext_logits(&mut ink, sw, ctx_small, dlen, &qq), softcap, &station_cands, gq, gq);
                let (pn, lpn, _, _) = score_cands(&eval_ext_logits(&mut ink, sw, ctx_small, dlen, &qn), softcap, &station_cands, gn, gn);
                ink.switch(home).unwrap();
                ink.drop_session(sw).unwrap();
                if pi <= 1 && cname == "full_8slot" {
                    assert!(pd == gd && lpd > -1.0, "INVALID_NOOP: full_8slot baseline broken on pair {pi} (lp={lpd})!");
                }
                p1_lines.push(format!(
                    "{{\"pair_id\":\"{}\",\"cond\":\"{}\",\"arm\":\"{}\",\"dir_ok\":{},\"dir_lp\":{:.5},\"ded_ok\":{},\"ded_lp\":{:.5},\"nbr_ok\":{},\"nbr_lp\":{:.5}}}",
                    pr.id, pr.cond, cname, pd == gd, lpd, pq == gq, lpq, pn == gn, lpn
                ));
            }
            ink.switch(home).unwrap();
            ink.drop_session(sb).unwrap();
            if (pi + 1) % 10 == 0 { eprintln!("  [Part 1] {}/{} done ({:.1}s)", pi + 1, pairs.len(), t_start.elapsed().as_secs_f64()); }
        }
        let mut f = File::create(Path::new(data_dir).join("m2c_part1_pass_sharing.jsonl")).unwrap();
        for l in &p1_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 2: H-M2 Causal Tensor (K vs V vs KV) & Stage Localization + Local-Win Predictability
    // =========================================================================
    if mode == "all" || mode == "part2" {
        eprintln!("\n=== [Part 2: H-M2] K/V & Stage Localization + Local-Window Delta Predictability on 40 pairs ===");
        let mut p2_lines: Vec<String> = Vec::new();
        for (pi, pr) in pairs.iter().enumerate() {
            let mut t_old = sys_toks.clone(); t_old.extend_from_slice(&ink.encode(&pr.doc_old, false));
            let mut t_new = sys_toks.clone(); t_new.extend_from_slice(&ink.encode(&pr.doc_new, false));
            assert_eq!(t_old.len(), t_new.len());
            let dlen = t_old.len();
            let diffs: Vec<usize> = (0..dlen).filter(|&i| t_old[i] != t_new[i]).collect();
            let p_start = diffs[0];
            let p_end = diffs[diffs.len() - 1] + 1;
            let sp3_end = (p_end + 3).min(dlen);

            let s_old = ink.new_session(ctx_small).unwrap();
            ink.switch(s_old).unwrap(); ink.prefill(&t_old).unwrap();
            let s_new = ink.new_session(ctx_small).unwrap();
            ink.switch(s_new).unwrap(); ink.prefill(&t_new).unwrap();

            // Local chunk-isolated re-encode (win=64 tokens before p_start, ZERO knowledge of remote document!)
            let win_s = p_start.saturating_sub(60);
            let win_toks = &t_new[win_s..sp3_end];
            let s_loc = ink.new_session(ctx_small).unwrap();
            ink.switch(s_loc).unwrap(); ink.prefill(win_toks).unwrap();
            let loc_rel_start = p_start - win_s;
            let span_len = sp3_end - p_start;

            // Measure cosine & R^2 between local-window delta and full-doc oracle delta on span+3!
            let kv_old = ink.read_global_kv_f32(s_old, p_start, sp3_end).unwrap();
            let kv_orc = ink.read_global_kv_f32(s_new, p_start, sp3_end).unwrap();
            let kv_loc = ink.read_global_kv_f32(s_loc, loc_rel_start, loc_rel_start + span_len).unwrap();
            let mut num_mse = 0.0f64;
            let mut den_var = 0.0f64;
            let mut dot = 0.0f64;
            let mut n_orc = 0.0f64;
            let mut n_loc = 0.0f64;
            for i in 0..kv_old.len() {
                let d_o = (kv_orc[i] - kv_old[i]) as f64;
                let d_l = (kv_loc[i] - kv_old[i]) as f64;
                let e = d_o - d_l;
                num_mse += e * e;
                den_var += d_o * d_o;
                dot += d_o * d_l;
                n_orc += d_o * d_o;
                n_loc += d_l * d_l;
            }
            let r2_local = 1.0 - num_mse / den_var.max(1e-12);
            let cos_local = dot / ((n_orc * n_loc).sqrt().max(1e-12));

            let qd = ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", pr.q_dir), true);
            let qq = ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", pr.q_ded), true);

            let ablations: [(&str, u8, u8, bool); 11] = [
                ("orc_kv_all8",     0xFF, 3, false),
                ("orc_k_only",      0xFF, 1, false),
                ("orc_v_only",      0xFF, 2, false),
                ("orc_prelude_L5",  0x01, 3, false),
                ("orc_core_p0",     0x06, 3, false),
                ("orc_core_p1",     0x30, 3, false),
                ("orc_core_p2",     0xC0, 3, false),
                ("orc_core_all6",   0xF6, 3, false),
                ("orc_coda_L23",    0x08, 3, false),
                ("orc_late_p2_coda",0xC8, 3, false),
                ("local_win64_kv",  0xFF, 3, true),
            ];
            for (aname, fmask, kmask, use_loc) in ablations {
                let sw = ink.fork_session(s_old, ctx_small).unwrap();
                if use_loc {
                    ink.patch_global_kv_offset(s_loc, sw, fmask, kmask, loc_rel_start, p_start, span_len).unwrap();
                } else {
                    ink.patch_global_kv_from(s_new, sw, fmask, kmask, p_start, sp3_end).unwrap();
                }
                let (pd, _, _, md) = score_cands(&eval_ext_logits(&mut ink, sw, ctx_small, dlen, &qd), softcap, &zone_cands, zone_id[&pr.z_old], zone_id[&pr.z_new]);
                let mut ded_ok = false;
                let mut ded_m = 0.0f64;
                if pr.cond == "rule_in_query" {
                    let (pq, _, _, mq) = score_cands(&eval_ext_logits(&mut ink, sw, ctx_small, dlen, &qq), softcap, &station_cands, station_id[&pr.s_old], station_id[&pr.s_new]);
                    ded_ok = pq == station_id[&pr.s_new];
                    ded_m = mq;
                }
                ink.switch(home).unwrap();
                ink.drop_session(sw).unwrap();
                p2_lines.push(format!(
                    "{{\"pair_id\":\"{}\",\"cond\":\"{}\",\"arm\":\"{}\",\"dir_ok\":{},\"dir_margin\":{:.4},\"ded_ok\":{},\"ded_margin\":{:.4},\"local_r2\":{:.4},\"local_cos\":{:.4}}}",
                    pr.id, pr.cond, aname, pd == zone_id[&pr.z_new], md, ded_ok, ded_m, r2_local, cos_local
                ));
            }
            ink.switch(home).unwrap();
            for s in [s_old, s_new, s_loc] { ink.drop_session(s).unwrap(); }
            if (pi + 1) % 10 == 0 { eprintln!("  [Part 2] {}/{} done ({:.1}s)", pi + 1, pairs.len(), t_start.elapsed().as_secs_f64()); }
        }
        let mut f = File::create(Path::new(data_dir).join("m2_part2_localization.jsonl")).unwrap();
        for l in &p2_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3: H-M2 32,768-Token Real Document x 300 Independent Edits + 3 Independent Clocks!
    // =========================================================================
    if mode == "all" || mode == "part3" || mode == "part34" {
        eprintln!("\n=== [Part 3: H-M2] 32K-Token Mutable .zrk RAM (300 Independent Edits, 3 Clocks) ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        eprintln!("  [Part 3] Base 32K doc length = {} tokens (ctx_32k={})", doc_len, ctx_32k);
        assert!(doc_len >= 28_000 && doc_len + 256 <= ctx_32k, "Unexpected 32K doc len {doc_len}");

        // Measure full 32K prefill baseline clock!
        let s_32k = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_32k).unwrap();
        let t_pre0 = Instant::now();
        ink.prefill(&base_toks).unwrap();
        let t_prefill_32k_ms = t_pre0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("  [Part 3] Full {}-tok prefill baseline = {:.1} ms ({:.2} s)", doc_len, t_prefill_32k_ms, t_prefill_32k_ms / 1000.0);

        let mut t_install_ms: Vec<f64> = Vec::new();
        let mut t_edit_ms: Vec<f64> = Vec::new();
        let mut t_useful_ms: Vec<f64> = Vec::new();
        let mut p3_lines: Vec<String> = Vec::new();

        let mut dir_ok_n = 0usize;
        let mut ded_ok_n = 0usize;
        let mut nbr_ok_n = 0usize;
        let mut stale_dir_old_n = 0usize;
        let mut total_n = 0usize;

        for line in BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap()).lines() {
            let l = line.unwrap();
            if l.trim().is_empty() { continue; }
            let p: Vec<&str> = l.split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3];
            let s_old_w = p[4]; let s_new_w = p[5]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]);
            let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]);
            let q_ded = unescape_tsv(p[10]);
            let q_nbr = unescape_tsv(p[11]);

            let old_stmt_toks = ink.encode(&format!(" {old_stmt}"), false);
            let new_stmt_toks = ink.encode(&format!(" {new_stmt}"), false);
            assert_eq!(old_stmt_toks.len(), new_stmt_toks.len(), "Token alignment mismatch on {edit_id}");
            let stmt_pos = find_subslice(&base_toks, &old_stmt_toks)
                .unwrap_or_else(|| panic!("Could not find ' {old_stmt}' in 32K doc"));
            let rel_diff = (0..old_stmt_toks.len()).find(|&k| old_stmt_toks[k] != new_stmt_toks[k]).unwrap();
            let p_start = stmt_pos + rel_diff;
            let span_len = 4usize.min(doc_len - p_start); // span + 3 token halo!

            // Fork mutable working 32K session (save original 4-token slice to restore in-place in 0.1ms!)
            let orig_slice = ink.read_global_kv_f32(s_32k, p_start, p_start + span_len).unwrap();

            // Clock 2: t_edit = tokenize local context (64-tok local window) + compile local Global-NoPE + install!
            let win_s = p_start.saturating_sub(60);
            let mut local_toks = base_toks[win_s..(p_start + span_len)].to_vec();
            let loc_rel = p_start - win_s;
            let t_e0 = Instant::now();
            // Simulate re-tokenizing the edited statement inside local window
            let _re_tok = ink.encode(&new_stmt, false);
            local_toks[loc_rel] = new_stmt_toks[rel_diff];
            let s_loc = ink.new_session(ctx_small).unwrap();
            ink.switch(s_loc).unwrap();
            ink.prefill(&local_toks).unwrap();

            // Clock 1: t_install = synchronized Metal blit + waitUntilCompleted() of prepared 4-token delta!
            let t_i0 = Instant::now();
            ink.patch_global_kv_offset(s_loc, s_32k, 0xFF, 3, loc_rel, p_start, span_len).unwrap();
            let ti_ms = t_i0.elapsed().as_secs_f64() * 1000.0;
            let te_ms = t_e0.elapsed().as_secs_f64() * 1000.0;

            // Evaluate direct, deductive (rule_in_query), and unchanged neighbor on the live 32,768-tok patched slab!
            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qq_t = ink.encode(&format!("\nQuestion: {q_ded}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);

            let t_u0 = Instant::now();
            let lg_d = eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qd_t);
            let tu_ms = te_ms + t_u0.elapsed().as_secs_f64() * 1000.0;
            let (pd, _, _, md) = score_cands(&lg_d, softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);

            let lg_q = eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qq_t);
            let (pq, _, _, mq) = score_cands(&lg_q, softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);

            let lg_n = eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qn_t);
            let (pn, _, _, _) = score_cands(&lg_n, softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);

            // Restore exact original 4-token slice in s_32k so all 300 edits are 100% independent!
            ink.write_global_kv_f32(s_32k, p_start, p_start + span_len, &orig_slice).unwrap();
            // Verify stale baseline on first 30 edits to confirm old fact is truly intact
            let mut stale_ok = true;
            if total_n < 30 {
                let lg_st = eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qd_t);
                let (pst, _, _, _) = score_cands(&lg_st, softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                stale_ok = pst == zone_id[z_old];
                if stale_ok { stale_dir_old_n += 1; }
            }

            ink.switch(home).unwrap();
            ink.drop_session(s_loc).unwrap();

            let ok_d = pd == zone_id[z_new];
            let ok_q = pq == station_id[s_new_w];
            let ok_n = pn == zone_id[nbr_z];
            if ok_d { dir_ok_n += 1; }
            if ok_q { ded_ok_n += 1; }
            if ok_n { nbr_ok_n += 1; }
            total_n += 1;
            t_install_ms.push(ti_ms);
            t_edit_ms.push(te_ms);
            t_useful_ms.push(tu_ms);

            p3_lines.push(format!(
                "{{\"edit_id\":\"{}\",\"p_start\":{},\"dir_ok\":{},\"dir_margin\":{:.4},\"ded_ok\":{},\"ded_margin\":{:.4},\"nbr_ok\":{},\"stale_ok\":{},\"t_install_ms\":{:.4},\"t_edit_ms\":{:.3},\"t_useful_ms\":{:.3}}}",
                edit_id, p_start, ok_d, md, ok_q, mq, ok_n, stale_ok, ti_ms, te_ms, tu_ms
            ));
            if total_n % 50 == 0 || total_n == 300 {
                eprintln!(
                    "  [Part 3 32K RAM] {}/300 done ({:.1}s) | dir={}/{} ded={}/{} nbr={}/{} | last t_inst={:.3}ms t_edit={:.1}ms",
                    total_n, t_start.elapsed().as_secs_f64(), dir_ok_n, total_n, ded_ok_n, total_n, nbr_ok_n, total_n, ti_ms, te_ms
                );
            }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_32k).unwrap();

        t_install_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t_edit_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        t_useful_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let mut f = File::create(Path::new(data_dir).join("m2_part3_32k_300edits.jsonl")).unwrap();
        for l in &p3_lines { writeln!(f, "{l}").unwrap(); }
        let summary = format!(
            "{{\n  \"doc_len_tokens\": {},\n  \"n_edits\": {},\n  \"t_prefill_32k_ms\": {:.2},\n  \"stale_check_30\": {}/30,\n  \"dir_ok\": {},\n  \"ded_ok\": {},\n  \"nbr_ok\": {},\n  \"t_install_ms\": {{\"p50\": {:.4}, \"p95\": {:.4}, \"max\": {:.4}}},\n  \"t_edit_ms\": {{\"p50\": {:.3}, \"p95\": {:.3}, \"max\": {:.3}}},\n  \"t_useful_ms\": {{\"p50\": {:.3}, \"p95\": {:.3}, \"max\": {:.3}}},\n  \"speedup_install_vs_prefill_x\": {:.1},\n  \"speedup_edit_vs_prefill_x\": {:.1}\n}}\n",
            doc_len, total_n, t_prefill_32k_ms, stale_dir_old_n, dir_ok_n, ded_ok_n, nbr_ok_n,
            percentile(&t_install_ms, 0.50), percentile(&t_install_ms, 0.95), *t_install_ms.last().unwrap(),
            percentile(&t_edit_ms, 0.50), percentile(&t_edit_ms, 0.95), *t_edit_ms.last().unwrap(),
            percentile(&t_useful_ms, 0.50), percentile(&t_useful_ms, 0.95), *t_useful_ms.last().unwrap(),
            t_prefill_32k_ms / percentile(&t_install_ms, 0.50).max(1e-6),
            t_prefill_32k_ms / percentile(&t_edit_ms, 0.50).max(1e-6),
        );
        // Fix valid JSON for stale_check_30
        let summary_json = summary.replace(&format!("{}/30", stale_dir_old_n), &format!("{}", stale_dir_old_n));
        std::fs::write(Path::new(data_dir).join("m2_part3_32k_summary.json"), summary_json).unwrap();
    }

    // =========================================================================
    // PART 4: H-M2C True Shared-Byte U^3=I 3-World Multiplexing (60 Aligned + 30 Independent Triples)
    // =========================================================================
    if mode == "all" || mode == "part4" || mode == "part34" {
        eprintln!("\n=== [Part 4: H-M2C] True Shared-Byte U^3=I 3-World Superposition Multiplexing (90 triples) ===");
        let mut p4_lines: Vec<String> = Vec::new();
        let mut ti = 0usize;
        for line in BufReader::new(File::open(Path::new(data_dir).join("m2c_triples_90.tsv")).unwrap()).lines() {
            let l = line.unwrap();
            if l.trim().is_empty() { continue; }
            let p: Vec<&str> = l.split('\t').collect();
            let tid = p[0];
            let tier = p[1]; // "aligned" or "indep"
            let zs = [p[2], p[3], p[4]];
            let docs = [unescape_tsv(p[5]), unescape_tsv(p[6]), unescape_tsv(p[7])];
            let q_raw = unescape_tsv(p[8]);
            let qs: [String; 3] = if tier == "indep" {
                let parts: Vec<&str> = q_raw.split("|||").collect();
                [parts[0].into(), parts[1].into(), parts[2].into()]
            } else {
                [q_raw.clone(), q_raw.clone(), q_raw]
            };

            let mut toks = Vec::new();
            let mut min_len = usize::MAX;
            for w in 0..3 {
                let mut t = sys_toks.clone();
                t.extend_from_slice(&ink.encode(&docs[w], false));
                min_len = min_len.min(t.len());
                toks.push(t);
            }
            let dlen = min_len;

            // Prefill all 3 worlds independently & extract their Global-NoPE fp16->f32 slabs [0..dlen)
            let mut sids = Vec::new();
            let mut kvs: Vec<Vec<f32>> = Vec::new();
            for w in 0..3 {
                let s = ink.new_session(ctx_small).unwrap();
                ink.switch(s).unwrap();
                ink.prefill(&toks[w][..dlen]).unwrap();
                kvs.push(ink.read_global_kv_f32(s, 0, dlen).unwrap());
                sids.push(s);
            }
            let total_elems = kvs[0].len();
            let n_vecs = total_elems / HD;
            // Layout: fi in 0..8, kv in 0..2 (0=K, 1=V), g in 0..8, pos in 0..dlen, hd in 0..128
            let vec_is_v = |vi: usize| -> bool {
                let stride_kv = NKV * dlen;
                ((vi / stride_kv) % 2) == 1
            };
            let vec_pos = |vi: usize| -> usize { vi % dlen };

            // Precompute 3-bit quantized separate banks (0.57x fp16 total bytes for all 3 worlds!)
            let q3_banks: Vec<Vec<f32>> = (0..3).map(|w| quantize_dequantize_3bit_lloyd(&kvs[w])).collect();

            // Precompute superposed banks:
            //   (a) trace0_Z3_V_only: K = K0 (shared), V_mux = (V0 + U*V1 + U^2*V2) / sqrt(3) on pos >= 4 (keep 4 BOS sinks!)
            //   (b) trace0_Z3_KV:     both K and V superposed with U^w on pos >= 4
            //   (c) pure_R120_V_only: naive 120-deg block rotation (tests cancellation!)
            //   (d) naive_linear_sum: V_mux = (V0 + V1 + V2) / 3.0 (no rotation!)
            //   (e) token_part_1_3:   pos % 3 == w keeps world w (1.00x bytes!)
            let inv_s3 = 1.0f32 / (3.0f32).sqrt();
            let mut bank_z3_v = vec![0.0f32; total_elems];
            let mut bank_z3_kv = vec![0.0f32; total_elems];
            let mut bank_r120_v = vec![0.0f32; total_elems];
            let mut bank_lin = vec![0.0f32; total_elems];
            let mut bank_tpart = vec![0.0f32; total_elems];
            let mut tmp1 = [0.0f32; HD];
            let mut tmp2 = [0.0f32; HD];
            let mut r1 = [0.0f32; HD];
            let mut r2 = [0.0f32; HD];

            for vi in 0..n_vecs {
                let off = vi * HD;
                let pos = vec_pos(vi);
                let is_v = vec_is_v(vi);
                let v0 = &kvs[0][off..off + HD];
                let v1 = &kvs[1][off..off + HD];
                let v2 = &kvs[2][off..off + HD];

                // Token partition: keep world (pos % 3) at each token position (preserve pos < 4 sinks)
                let wp = if pos < 4 { 0 } else { pos % 3 };
                bank_tpart[off..off + HD].copy_from_slice(&kvs[wp][off..off + HD]);

                if pos < 4 {
                    bank_z3_v[off..off + HD].copy_from_slice(v0);
                    bank_z3_kv[off..off + HD].copy_from_slice(v0);
                    bank_r120_v[off..off + HD].copy_from_slice(v0);
                    bank_lin[off..off + HD].copy_from_slice(v0);
                    continue;
                }

                apply_mat128(&u_z3, v1, &mut tmp1);
                apply_mat128(&u2_z3, v2, &mut tmp2);
                for j in 0..HD {
                    bank_z3_kv[off + j] = (v0[j] + tmp1[j] + tmp2[j]) * inv_s3;
                    bank_lin[off + j] = (v0[j] + v1[j] + v2[j]) / 3.0;
                }
                if is_v {
                    apply_mat128(&u_r120, v1, &mut r1);
                    apply_mat128(&u2_r120, v2, &mut r2);
                    for j in 0..HD {
                        bank_z3_v[off + j] = bank_z3_kv[off + j];
                        bank_r120_v[off + j] = (v0[j] + r1[j] + r2[j]) * inv_s3;
                    }
                } else {
                    bank_z3_v[off..off + HD].copy_from_slice(v0);
                    bank_r120_v[off..off + HD].copy_from_slice(v0);
                }
            }

            // Decode helper: apply inverse rotation U^{-sel} (since U^3 = I: sel=0->I, sel=1->U^2, sel=2->U)
            let decode_bank = |bank: &[f32], mat_u: &[f32; HD * HD], mat_u2: &[f32; HD * HD], sel: usize, v_only: bool, scale_back: f32| -> Vec<f32> {
                let mut out = bank.to_vec();
                let mut tmp = [0.0f32; HD];
                for vi in 0..n_vecs {
                    let pos = vec_pos(vi);
                    if pos < 4 { continue; }
                    if v_only && !vec_is_v(vi) { continue; }
                    let off = vi * HD;
                    if sel == 0 {
                        for j in 0..HD { out[off + j] *= scale_back; }
                    } else {
                        let m = if sel == 1 { mat_u2 } else { mat_u };
                        apply_mat128(m, &bank[off..off + HD], &mut tmp);
                        for j in 0..HD { out[off + j] = tmp[j] * scale_back; }
                    }
                }
                out
            };

            let q_toks: Vec<Vec<u32>> = (0..3)
                .map(|w| ink.encode(&format!("\nQuestion: {}<|end_message|><|message_model|><|content_text|>", qs[w]), true))
                .collect();
            let g_ids = [zone_id[zs[0]], zone_id[zs[1]], zone_id[zs[2]]];
            let sw = ink.fork_session(sids[0], ctx_small).unwrap();

            let s3 = (3.0f32).sqrt();
            // Evaluate all 8 arms across all 3 target worlds w=0,1,2!
            let arms = [
                "oracle_3x_banks",
                "q3_3x_separate",
                "trace0_Z3_V_only",
                "trace0_Z3_KV",
                "pure_R120_V_only",
                "naive_linear_sum",
                "token_part_1_3",
                "wrong_selector_Z3",
            ];
            for arm in arms {
                let mut w_ok = [false; 3];
                let mut w_preds = [0u32; 3];
                let mut w_lps = [0.0f64; 3];
                for w in 0..3 {
                    let dec: Vec<f32> = match arm {
                        "oracle_3x_banks"   => kvs[w].clone(),
                        "q3_3x_separate"    => q3_banks[w].clone(),
                        "trace0_Z3_V_only"  => decode_bank(&bank_z3_v, &u_z3, &u2_z3, w, true, s3),
                        "trace0_Z3_KV"      => decode_bank(&bank_z3_kv, &u_z3, &u2_z3, w, false, s3),
                        "pure_R120_V_only"  => decode_bank(&bank_r120_v, &u_r120, &u2_r120, w, true, s3),
                        "naive_linear_sum"  => bank_lin.clone(),
                        "token_part_1_3"    => bank_tpart.clone(),
                        "wrong_selector_Z3" => decode_bank(&bank_z3_v, &u_z3, &u2_z3, (w + 1) % 3, true, s3),
                        _ => unreachable!(),
                    };
                    ink.write_global_kv_f32(sw, 0, dlen, &dec).unwrap();
                    let lg = eval_ext_logits(&mut ink, sw, ctx_small, dlen, &q_toks[w]);
                    let (pred, lp, _, _) = score_cands(&lg, softcap, &zone_cands, g_ids[w], g_ids[w]);
                    w_ok[w] = pred == g_ids[w];
                    w_preds[w] = pred;
                    w_lps[w] = lp;
                }
                let joint3 = w_ok[0] && w_ok[1] && w_ok[2];
                // Check selector hit-rate against the 3 worlds' zone IDs for confusion matrix
                let pred_w: [i32; 3] = [
                    g_ids.iter().position(|&g| g == w_preds[0]).map(|x| x as i32).unwrap_or(-1),
                    g_ids.iter().position(|&g| g == w_preds[1]).map(|x| x as i32).unwrap_or(-1),
                    g_ids.iter().position(|&g| g == w_preds[2]).map(|x| x as i32).unwrap_or(-1),
                ];
                p4_lines.push(format!(
                    "{{\"triple_id\":\"{}\",\"tier\":\"{}\",\"arm\":\"{}\",\"joint_all3\":{},\"w0_ok\":{},\"w1_ok\":{},\"w2_ok\":{},\"pred_world\":[{},{},{}],\"mean_lp\":{:.4}}}",
                    tid, tier, arm, joint3, w_ok[0], w_ok[1], w_ok[2], pred_w[0], pred_w[1], pred_w[2], (w_lps[0] + w_lps[1] + w_lps[2]) / 3.0
                ));
            }
            ink.switch(home).unwrap();
            ink.drop_session(sw).unwrap();
            for s in sids { ink.drop_session(s).unwrap(); }
            ti += 1;
            if ti % 15 == 0 || ti == 90 {
                eprintln!("  [Part 4 Multiplex] {}/90 triples done ({:.1}s)", ti, t_start.elapsed().as_secs_f64());
            }
        }
        let mut f = File::create(Path::new(data_dir).join("m2c_part4_multiplex.jsonl")).unwrap();
        for l in &p4_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3B: Diagnostic Cure for 32K Local Compilation (BOS Sink Prefix + Halo Sweep vs 32K Oracle!)
    // =========================================================================
    if mode == "part3_bos" {
        eprintln!("\n=== [Part 3B: H-M2 BOS-Sink Cure] Testing BOS prefix + halo width on 30,881-tok doc (30 edits) ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        let s_32k = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_32k).unwrap();
        ink.prefill(&base_toks).unwrap();

        let all_lines: Vec<String> = BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap())
            .lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).collect();
        // Sample 30 edits uniformly across the entire 30,881-tok doc (0, 10, 20, ..., 290)
        let idxs: Vec<usize> = (0..30).map(|k| k * 10).collect();
        let arms: [(&str, bool, usize, usize); 5] = [
            ("no_bos_w64_sp4",   false, 60,  4),
            ("bos_w64_sp4",      true,  60,  4),
            ("bos_w64_sp16",     true,  60,  16),
            ("bos_w256_sp16",    true,  256, 16),
            ("bos_w256_sp64",    true,  256, 64),
        ];
        let mut out_lines: Vec<String> = Vec::new();
        for (ei, &row_i) in idxs.iter().enumerate() {
            let p: Vec<&str> = all_lines[row_i].split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3];
            let s_old_w = p[4]; let s_new_w = p[5]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]); let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]); let q_ded = unescape_tsv(p[10]); let q_nbr = unescape_tsv(p[11]);

            let old_t = ink.encode(&format!(" {old_stmt}"), false);
            let new_t = ink.encode(&format!(" {new_stmt}"), false);
            let stmt_pos = find_subslice(&base_toks, &old_t).unwrap();
            let rel_diff = (0..old_t.len()).find(|&k| old_t[k] != new_t[k]).unwrap();
            let p_start = stmt_pos + rel_diff;

            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qq_t = ink.encode(&format!("\nQuestion: {q_ded}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);

            // On first 3 edits (pos ~79, ~1100, ~2100), also test exact full-32K oracle prefill!
            if ei < 3 {
                let mut edited_32k = base_toks.clone();
                edited_32k[p_start] = new_t[rel_diff];
                let s_orc = ink.new_session(ctx_32k).unwrap();
                ink.switch(s_orc).unwrap();
                ink.prefill(&edited_32k).unwrap();
                let (po, _, _, mo) = score_cands(&eval_ext_logits(&mut ink, s_orc, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                let (pqo, _, _, mqo) = score_cands(&eval_ext_logits(&mut ink, s_orc, ctx_32k, doc_len, &qq_t), softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
                // Also test patching ONLY span+16 from full-32K oracle into s_32k!
                let orig64 = ink.read_global_kv_f32(s_32k, p_start, (p_start + 64).min(doc_len)).unwrap();
                ink.patch_global_kv_offset(s_orc, s_32k, 0xFF, 3, p_start, p_start, 16.min(doc_len - p_start)).unwrap();
                let (pop, _, _, mop) = score_cands(&eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                ink.write_global_kv_f32(s_32k, p_start, (p_start + 64).min(doc_len), &orig64).unwrap();
                eprintln!("  [32K ORACLE ei={ei} pos={p_start}] full_oracle: dir={} ({:+.2}) ded={} ({:+.2}) | orc_sp16_patch: dir={} ({:+.2})",
                    po == zone_id[z_new], mo, pqo == station_id[s_new_w], mqo, pop == zone_id[z_new], mop);
                ink.switch(home).unwrap();
                ink.drop_session(s_orc).unwrap();
            }

            let max_sp = 64usize.min(doc_len - p_start);
            let orig_slice = ink.read_global_kv_f32(s_32k, p_start, p_start + max_sp).unwrap();

            for (aname, use_bos, pre_w, sp_len) in arms {
                let sp = sp_len.min(doc_len - p_start);
                let win_s = p_start.saturating_sub(pre_w);
                let mut local_toks: Vec<u32> = Vec::new();
                let bos_len = if use_bos && win_s > sys_toks.len() {
                    local_toks.extend_from_slice(&sys_toks);
                    sys_toks.len()
                } else { 0 };
                let loc_rel = bos_len + (p_start - win_s);
                local_toks.extend_from_slice(&base_toks[win_s..(p_start + sp)]);
                local_toks[loc_rel] = new_t[rel_diff];

                let t_e0 = Instant::now();
                let s_loc = ink.new_session(ctx_small).unwrap();
                ink.switch(s_loc).unwrap();
                ink.prefill(&local_toks).unwrap();
                let t_i0 = Instant::now();
                ink.patch_global_kv_offset(s_loc, s_32k, 0xFF, 3, loc_rel, p_start, sp).unwrap();
                let ti = t_i0.elapsed().as_secs_f64() * 1000.0;
                let te = t_e0.elapsed().as_secs_f64() * 1000.0;

                let (pd, _, _, md) = score_cands(&eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                let (pq, _, _, mq) = score_cands(&eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qq_t), softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
                let (pn, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_32k, ctx_32k, doc_len, &qn_t), softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);

                ink.write_global_kv_f32(s_32k, p_start, p_start + max_sp, &orig_slice).unwrap();
                ink.switch(home).unwrap();
                ink.drop_session(s_loc).unwrap();

                out_lines.push(format!(
                    "{{\"edit_id\":\"{}\",\"p_start\":{},\"arm\":\"{}\",\"dir_ok\":{},\"dir_m\":{:.3},\"ded_ok\":{},\"ded_m\":{:.3},\"nbr_ok\":{},\"t_inst\":{:.3},\"t_edit\":{:.1}}}",
                    edit_id, p_start, aname, pd == zone_id[z_new], md, pq == station_id[s_new_w], mq, pn == zone_id[nbr_z], ti, te
                ));
            }
            if (ei + 1) % 10 == 0 { eprintln!("  [Part 3B] {}/30 done ({:.1}s)", ei + 1, t_start.elapsed().as_secs_f64()); }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_32k).unwrap();
        let mut f = File::create(Path::new(data_dir).join("m2_part3b_bos_cure.jsonl")).unwrap();
        for l in &out_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3C: Monolithic Norm-Matched Full-Section Patch vs Page-Aligned Block-Diagonal .zrk RAM (30 edits on 30.9K)
    // =========================================================================
    if mode == "part3_pages" {
        eprintln!("\n=== [Part 3C: H-M2] Monolithic Full-Section+NormMatch vs Page-Aligned .zrk RAM (30,881 toks, 30 edits) ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        let s_mono = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_mono).unwrap();
        ink.prefill(&base_toks).unwrap();

        // Build Page-Aligned (Block-Diagonal) .zrk RAM: 300 section pages (~103 toks each) prefilled independently with BOS prefix!
        let all_lines: Vec<String> = BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap())
            .lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).collect();

        // Split base_doc by "\n" into header + 300 section lines, prefill each section page with sys_toks prefix,
        // and stitch ONLY the section tokens (no duplicate BOS!) into s_paged!
        let s_paged = ink.fork_session(s_mono, ctx_32k).unwrap(); // keeps BOS prefix at [0..sys_toks.len())
        let mut sec_spans: Vec<(usize, usize)> = Vec::new();
        let mut cursor = sys_toks.len();
        // Find exact token span for each "[Section XXX]" in base_toks
        let mut sec_starts: Vec<usize> = Vec::new();
        for i in 0..300 {
            let tag = ink.encode(&format!("[Section {i:03}]"), false);
            let pos = find_subslice(&base_toks[cursor.saturating_sub(4)..], &tag)
                .map(|rel| cursor.saturating_sub(4) + rel)
                .unwrap_or_else(|| find_subslice(&base_toks, &tag).unwrap());
            sec_starts.push(pos);
            cursor = pos + tag.len();
        }
        for i in 0..300 {
            let st = sec_starts[i];
            let en = if i + 1 < 300 { sec_starts[i + 1] } else { doc_len };
            sec_spans.push((st, en));
        }

        // Prefill all 300 pages independently (in ~45s total on M5 Max!) and install into s_paged
        let t_pg_build = Instant::now();
        for (i, &(st, en)) in sec_spans.iter().enumerate() {
            let mut p_toks = sys_toks.clone();
            p_toks.extend_from_slice(&base_toks[st..en]);
            let spg = ink.new_session(ctx_small).unwrap();
            ink.switch(spg).unwrap();
            ink.prefill(&p_toks).unwrap();
            ink.patch_global_kv_offset(spg, s_paged, 0xFF, 3, sys_toks.len(), st, en - st).unwrap();
            ink.switch(home).unwrap();
            ink.drop_session(spg).unwrap();
            if (i + 1) % 100 == 0 {
                eprintln!("  [Page-Aligned RAM Build] {}/300 pages ({:.1}s)", i + 1, t_pg_build.elapsed().as_secs_f64());
            }
        }

        // Compare on 30 uniformly spaced edits (0, 10, ..., 290):
        //   (1) mono_stale_base: unedited monolithic 32K (checks old-fact accuracy ceiling!)
        //   (2) paged_stale_base: unedited page-aligned 32K (checks whether page-aligned preserves base recall!)
        //   (3) mono_sec_raw: monolithic 32K patched with full-section [st..en) compiled with BOS
        //   (4) mono_sec_norm: same as (3) with per-slot/KV RMS norm matched to overwritten monolithic slice
        //   (5) paged_sec_edit: page-aligned 32K patched with ONLY the single edited page [st..en) (BIT-EXACT page update!)
        let idxs: Vec<usize> = (0..30).map(|k| k * 10).collect();
        let mut lines_out: Vec<String> = Vec::new();
        for (ei, &row_i) in idxs.iter().enumerate() {
            let p: Vec<&str> = all_lines[row_i].split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3];
            let s_old_w = p[4]; let s_new_w = p[5]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]); let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]); let q_ded = unescape_tsv(p[10]); let q_nbr = unescape_tsv(p[11]);

            let (st, en) = sec_spans[row_i];
            let sec_len = en - st;
            let old_t = ink.encode(&format!(" {old_stmt}"), false);
            let new_t = ink.encode(&format!(" {new_stmt}"), false);
            let stmt_pos = find_subslice(&base_toks[st..en], &old_t).unwrap() + st;
            let rel_diff = (0..old_t.len()).find(|&k| old_t[k] != new_t[k]).unwrap();
            let p_start = stmt_pos + rel_diff;

            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qq_t = ink.encode(&format!("\nQuestion: {q_ded}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);

            // (1) & (2): Check stale base accuracy on both monolithic & page-aligned!
            let (pm0, _, _, mm0) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
            let (pp0, _, _, mp0) = score_cands(&eval_ext_logits(&mut ink, s_paged, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
            lines_out.push(format!("{{\"edit_id\":\"{edit_id}\",\"arm\":\"mono_stale_old\",\"ok\":{},\"m\":{:.3}}}", pm0 == zone_id[z_old], -mm0));
            lines_out.push(format!("{{\"edit_id\":\"{edit_id}\",\"arm\":\"paged_stale_old\",\"ok\":{},\"m\":{:.3}}}", pp0 == zone_id[z_old], -mp0));

            // Compile edited single page [sys_toks | edited_section] ONCE!
            let mut edit_page = sys_toks.clone();
            edit_page.extend_from_slice(&base_toks[st..en]);
            edit_page[sys_toks.len() + (p_start - st)] = new_t[rel_diff];
            let t_e0 = Instant::now();
            let s_ep = ink.new_session(ctx_small).unwrap();
            ink.switch(s_ep).unwrap();
            ink.prefill(&edit_page).unwrap();

            // (5) Page-Aligned RAM edit (BIT-EXACT single-page replacement!)
            let orig_pg = ink.read_global_kv_f32(s_paged, st, en).unwrap();
            let t_i0 = Instant::now();
            ink.patch_global_kv_offset(s_ep, s_paged, 0xFF, 3, sys_toks.len(), st, sec_len).unwrap();
            let ti_ms = t_i0.elapsed().as_secs_f64() * 1000.0;
            let te_ms = t_e0.elapsed().as_secs_f64() * 1000.0;
            let (pd5, _, _, md5) = score_cands(&eval_ext_logits(&mut ink, s_paged, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
            let (pq5, _, _, mq5) = score_cands(&eval_ext_logits(&mut ink, s_paged, ctx_32k, doc_len, &qq_t), softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
            let (pn5, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_paged, ctx_32k, doc_len, &qn_t), softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);
            ink.write_global_kv_f32(s_paged, st, en, &orig_pg).unwrap();
            lines_out.push(format!(
                "{{\"edit_id\":\"{edit_id}\",\"arm\":\"paged_sec_edit\",\"dir_ok\":{},\"dir_m\":{:.3},\"ded_ok\":{},\"ded_m\":{:.3},\"nbr_ok\":{},\"t_inst\":{:.3},\"t_edit\":{:.1}}}",
                pd5 == zone_id[z_new], md5, pq5 == station_id[s_new_w], mq5, pn5 == zone_id[nbr_z], ti_ms, te_ms
            ));

            // (3) Monolithic raw full-section patch
            let orig_mn = ink.read_global_kv_f32(s_mono, st, en).unwrap();
            let new_kv = ink.read_global_kv_f32(s_ep, sys_toks.len(), sys_toks.len() + sec_len).unwrap();
            ink.write_global_kv_f32(s_mono, st, en, &new_kv).unwrap();
            let (pd3, _, _, md3) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
            let (pq3, _, _, mq3) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qq_t), softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
            lines_out.push(format!(
                "{{\"edit_id\":\"{edit_id}\",\"arm\":\"mono_sec_raw\",\"dir_ok\":{},\"dir_m\":{:.3},\"ded_ok\":{},\"ded_m\":{:.3}}}",
                pd3 == zone_id[z_new], md3, pq3 == station_id[s_new_w], mq3
            ));

            // (4) Monolithic RMS-norm-matched full-section patch (per fi x kv x head RMS scaling!)
            let mut norm_kv = new_kv.clone();
            let block_len = sec_len * HD;
            for b in 0..(norm_kv.len() / block_len) {
                let s0 = b * block_len;
                let s1 = s0 + block_len;
                let rms_old = (orig_mn[s0..s1].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (block_len as f64)).sqrt().max(1e-6);
                let rms_new = (new_kv[s0..s1].iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (block_len as f64)).sqrt().max(1e-6);
                let scale = (rms_old / rms_new) as f32;
                for i in s0..s1 { norm_kv[i] *= scale; }
            }
            ink.write_global_kv_f32(s_mono, st, en, &norm_kv).unwrap();
            let (pd4, _, _, md4) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
            let (pq4, _, _, mq4) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qq_t), softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
            lines_out.push(format!(
                "{{\"edit_id\":\"{edit_id}\",\"arm\":\"mono_sec_norm\",\"dir_ok\":{},\"dir_m\":{:.3},\"ded_ok\":{},\"ded_m\":{:.3}}}",
                pd4 == zone_id[z_new], md4, pq4 == station_id[s_new_w], mq4
            ));

            ink.write_global_kv_f32(s_mono, st, en, &orig_mn).unwrap();
            ink.switch(home).unwrap();
            ink.drop_session(s_ep).unwrap();
            if (ei + 1) % 10 == 0 { eprintln!("  [Part 3C] {}/30 done ({:.1}s)", ei + 1, t_start.elapsed().as_secs_f64()); }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_paged).unwrap();
        ink.drop_session(s_mono).unwrap();
        let mut f = File::create(Path::new(data_dir).join("m2_part3c_paged_vs_mono.jsonl")).unwrap();
        for l in &lines_out { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3D: Clean Causal Test of [p_start..en) Tail-Only Patch (Zero Post-BOS Sink!) + Full-Window Context
    // =========================================================================
    if mode == "part3_tail" {
        eprintln!("\n=== [Part 3D: H-M2 Tail-Only Patch Test] Testing [p_start..en) (no post-BOS sink!) on 30,881-tok doc (30 edits) ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        let s_mono = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_mono).unwrap();
        ink.prefill(&base_toks).unwrap();

        let all_lines: Vec<String> = BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap())
            .lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).collect();

        let mut sec_starts: Vec<usize> = Vec::new();
        let mut cursor = sys_toks.len();
        for i in 0..300 {
            let tag = ink.encode(&format!("[Section {i:03}]"), false);
            let pos = find_subslice(&base_toks[cursor.saturating_sub(4)..], &tag)
                .map(|rel| cursor.saturating_sub(4) + rel)
                .unwrap_or_else(|| find_subslice(&base_toks, &tag).unwrap());
            sec_starts.push(pos);
            cursor = pos + tag.len();
        }
        let sec_spans: Vec<(usize, usize)> = (0..300)
            .map(|i| (sec_starts[i], if i + 1 < 300 { sec_starts[i + 1] } else { doc_len }))
            .collect();

        let idxs: Vec<usize> = (0..30).map(|k| k * 10).collect();
        // Compare 3 surgical patch horizons from a [sys_toks | prev_512 | section_i | next_128] local re-encode:
        //   (1) tail_sec:       blit ONLY [p_start .. en) (~60 toks, zero post-BOS overwrite!)
        //   (2) tail_sec_plus64: blit ONLY [p_start .. en + 64) (~124 toks)
        //   (3) tail_sec_plus256: blit ONLY [p_start .. en + 256) (~316 toks)
        //   (4) full_win_from_st: blit [st .. en) (control reproducing 11/30)
        // Also log exact top-1 predicted zone word for diagnostics!
        let mut out_lines: Vec<String> = Vec::new();
        for (ei, &row_i) in idxs.iter().enumerate() {
            let p: Vec<&str> = all_lines[row_i].split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3];
            let s_old_w = p[4]; let s_new_w = p[5]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]); let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]); let q_ded = unescape_tsv(p[10]); let q_nbr = unescape_tsv(p[11]);

            let (st, en) = sec_spans[row_i];
            let old_t = ink.encode(&format!(" {old_stmt}"), false);
            let new_t = ink.encode(&format!(" {new_stmt}"), false);
            let stmt_pos = find_subslice(&base_toks[st..en], &old_t).unwrap() + st;
            let rel_diff = (0..old_t.len()).find(|&k| old_t[k] != new_t[k]).unwrap();
            let p_start = stmt_pos + rel_diff;

            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qq_t = ink.encode(&format!("\nQuestion: {q_ded}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);

            // Compile local window: [sys_toks | base_toks[win_s .. win_e]] where win_s = st - 256, win_e = en + 256
            let win_s = st.saturating_sub(256);
            let win_e = (en + 256).min(doc_len);
            let mut loc_toks: Vec<u32> = Vec::new();
            let bos_len = if win_s > sys_toks.len() {
                loc_toks.extend_from_slice(&sys_toks);
                sys_toks.len()
            } else { 0 };
            loc_toks.extend_from_slice(&base_toks[win_s..win_e]);
            let loc_p_start = bos_len + (p_start - win_s);
            let loc_st = bos_len + (st - win_s);
            loc_toks[loc_p_start] = new_t[rel_diff];

            let t_e0 = Instant::now();
            let s_loc = ink.new_session(ctx_small).unwrap();
            ink.switch(s_loc).unwrap();
            ink.prefill(&loc_toks).unwrap();
            let t_comp_ms = t_e0.elapsed().as_secs_f64() * 1000.0;

            let max_end = win_e;
            let orig_all = ink.read_global_kv_f32(s_mono, st, max_end).unwrap();

            let configs: [(&str, usize, usize, usize); 4] = [
                ("tail_sec",         loc_p_start, p_start, en - p_start),
                ("tail_sec_plus64",  loc_p_start, p_start, (en + 64).min(doc_len) - p_start),
                ("tail_sec_plus256", loc_p_start, p_start, (en + 256).min(doc_len) - p_start),
                ("from_st_to_en",    loc_st,      st,      en - st),
            ];
            for (aname, src_o, dst_o, plen) in configs {
                let t_i0 = Instant::now();
                ink.patch_global_kv_offset(s_loc, s_mono, 0xFF, 3, src_o, dst_o, plen).unwrap();
                let ti_ms = t_i0.elapsed().as_secs_f64() * 1000.0;

                let lg_d = eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t);
                let (pd, lpo, lpn, md) = score_cands(&lg_d, softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                let lg_q = eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qq_t);
                let (pq, _, _, mq) = score_cands(&lg_q, softcap, &station_cands, station_id[s_old_w], station_id[s_new_w]);
                let lg_n = eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qn_t);
                let (pn, _, _, _) = score_cands(&lg_n, softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);

                let pred_w = zones.iter().find(|&&z| zone_id[z] == pd).copied().unwrap_or("?");
                ink.write_global_kv_f32(s_mono, st, max_end, &orig_all).unwrap();
                out_lines.push(format!(
                    "{{\"edit_id\":\"{edit_id}\",\"pos\":{p_start},\"arm\":\"{aname}\",\"dir_ok\":{},\"pred\":\"{pred_w}\",\"old\":\"{z_old}\",\"new\":\"{z_new}\",\"lpo\":{lpo:.2},\"lpn\":{lpn:.2},\"dir_m\":{md:.2},\"ded_ok\":{},\"ded_m\":{mq:.2},\"nbr_ok\":{},\"t_inst\":{ti_ms:.3},\"t_comp\":{t_comp_ms:.1}}}",
                    pd == zone_id[z_new], pq == station_id[s_new_w], pn == zone_id[nbr_z]
                ));
            }
            ink.switch(home).unwrap();
            ink.drop_session(s_loc).unwrap();
            if (ei + 1) % 10 == 0 { eprintln!("  [Part 3D] {}/30 done ({:.1}s)", ei + 1, t_start.elapsed().as_secs_f64()); }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_mono).unwrap();
        let mut f = File::create(Path::new(data_dir).join("m2_part3d_tail_patch.jsonl")).unwrap();
        for l in &out_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3E: Exact SWA-Window Context Sweep (pre_w in {256, 512, 1024}, blit [st..en) vs [st..en+64)) on 30.9K doc!
    // =========================================================================
    if mode == "part3_swa" {
        eprintln!("\n=== [Part 3E: H-M2 SWA-Window Sweep] Testing pre_w=256/512/1024 on 30,881-tok doc (30 edits) ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        let s_mono = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_mono).unwrap();
        ink.prefill(&base_toks).unwrap();

        let all_lines: Vec<String> = BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap())
            .lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).collect();
        let mut sec_starts: Vec<usize> = Vec::new();
        let mut cursor = sys_toks.len();
        for i in 0..300 {
            let tag = ink.encode(&format!("[Section {i:03}]"), false);
            let pos = find_subslice(&base_toks[cursor.saturating_sub(4)..], &tag)
                .map(|rel| cursor.saturating_sub(4) + rel)
                .unwrap_or_else(|| find_subslice(&base_toks, &tag).unwrap());
            sec_starts.push(pos);
            cursor = pos + tag.len();
        }
        let sec_spans: Vec<(usize, usize)> = (0..300)
            .map(|i| (sec_starts[i], if i + 1 < 300 { sec_starts[i + 1] } else { doc_len }))
            .collect();

        let idxs: Vec<usize> = (0..30).map(|k| k * 10).collect();
        let arms: [(&str, usize, usize); 4] = [
            ("pre256_sec",     256,  0),
            ("pre512_sec",     512,  0),
            ("pre1024_sec",    1024, 0),
            ("pre1024_sec64",  1024, 64),
        ];
        let mut out_lines: Vec<String> = Vec::new();
        for (ei, &row_i) in idxs.iter().enumerate() {
            let p: Vec<&str> = all_lines[row_i].split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]); let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]); let q_nbr = unescape_tsv(p[11]);

            let (st, en) = sec_spans[row_i];
            let old_t = ink.encode(&format!(" {old_stmt}"), false);
            let new_t = ink.encode(&format!(" {new_stmt}"), false);
            let stmt_pos = find_subslice(&base_toks[st..en], &old_t).unwrap() + st;
            let rel_diff = (0..old_t.len()).find(|&k| old_t[k] != new_t[k]).unwrap();
            let p_start = stmt_pos + rel_diff;

            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);
            let max_end = (en + 64).min(doc_len);
            let orig_all = ink.read_global_kv_f32(s_mono, st, max_end).unwrap();

            for (aname, pre_w, post_extra) in arms {
                let win_s = st.saturating_sub(pre_w);
                let win_e = (en + post_extra).min(doc_len);
                let mut loc_toks: Vec<u32> = Vec::new();
                let bos_len = if win_s > sys_toks.len() {
                    loc_toks.extend_from_slice(&sys_toks);
                    sys_toks.len()
                } else { 0 };
                loc_toks.extend_from_slice(&base_toks[win_s..win_e]);
                let loc_p_start = bos_len + (p_start - win_s);
                let loc_st = bos_len + (st - win_s);
                loc_toks[loc_p_start] = new_t[rel_diff];

                let t_e0 = Instant::now();
                let s_loc = ink.new_session(ctx_small).unwrap();
                ink.switch(s_loc).unwrap();
                ink.prefill(&loc_toks).unwrap();
                let t_i0 = Instant::now();
                ink.patch_global_kv_offset(s_loc, s_mono, 0xFF, 3, loc_st, st, win_e - st).unwrap();
                let ti_ms = t_i0.elapsed().as_secs_f64() * 1000.0;
                let te_ms = t_e0.elapsed().as_secs_f64() * 1000.0;

                let (pd, _, _, md) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                let (pn, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qn_t), softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);

                ink.write_global_kv_f32(s_mono, st, max_end, &orig_all).unwrap();
                ink.switch(home).unwrap();
                ink.drop_session(s_loc).unwrap();
                out_lines.push(format!(
                    "{{\"edit_id\":\"{edit_id}\",\"pos\":{p_start},\"arm\":\"{aname}\",\"dir_ok\":{},\"dir_m\":{md:.2},\"nbr_ok\":{},\"t_inst\":{ti_ms:.3},\"t_edit\":{te_ms:.1}}}",
                    pd == zone_id[z_new], pn == zone_id[nbr_z]
                ));
            }
            if (ei + 1) % 10 == 0 { eprintln!("  [Part 3E] {}/30 done ({:.1}s)", ei + 1, t_start.elapsed().as_secs_f64()); }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_mono).unwrap();
        let mut f = File::create(Path::new(data_dir).join("m2_part3e_swa_sweep.jsonl")).unwrap();
        for l in &out_lines { writeln!(f, "{l}").unwrap(); }
    }

    // =========================================================================
    // PART 3F: H-M2 Full 300-Edit Confirmation on 30,881-Tok Monolithic .zrk RAM (pre512_sec + exact neighbor flip check!)
    // =========================================================================
    if mode == "part3_confirm300" {
        eprintln!("\n=== [Part 3F: H-M2 300-Edit Confirmation] pre512_sec on 30,881-tok monolithic .zrk RAM ===");
        let base_doc = std::fs::read_to_string(Path::new(data_dir).join("m2_32k_base_doc.txt")).unwrap();
        let mut base_toks = sys_toks.clone();
        base_toks.extend_from_slice(&ink.encode(&base_doc, false));
        let doc_len = base_toks.len();
        let s_mono = ink.new_session(ctx_32k).unwrap();
        ink.switch(s_mono).unwrap();
        let t_p0 = Instant::now();
        ink.prefill(&base_toks).unwrap();
        let t_prefill_ms = t_p0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("  [Part 3F] Full {doc_len}-tok prefill baseline = {t_prefill_ms:.1} ms");

        let all_lines: Vec<String> = BufReader::new(File::open(Path::new(data_dir).join("m2_32k_edits_300.tsv")).unwrap())
            .lines().map(|l| l.unwrap()).filter(|l| !l.trim().is_empty()).collect();
        let mut sec_starts: Vec<usize> = Vec::new();
        let mut cursor = sys_toks.len();
        for i in 0..300 {
            let tag = ink.encode(&format!("[Section {i:03}]"), false);
            let pos = find_subslice(&base_toks[cursor.saturating_sub(4)..], &tag)
                .map(|rel| cursor.saturating_sub(4) + rel)
                .unwrap_or_else(|| find_subslice(&base_toks, &tag).unwrap());
            sec_starts.push(pos);
            cursor = pos + tag.len();
        }
        let sec_spans: Vec<(usize, usize)> = (0..300)
            .map(|i| (sec_starts[i], if i + 1 < 300 { sec_starts[i + 1] } else { doc_len }))
            .collect();

        let mut ti_all: Vec<f64> = Vec::new();
        let mut te_all: Vec<f64> = Vec::new();
        let mut tu_all: Vec<f64> = Vec::new();
        let mut out_lines: Vec<String> = Vec::new();
        let mut dir_ok_n = 0usize;
        let mut dir_mpos_n = 0usize;
        let mut nbr_flip_n = 0usize;
        let mut nbr_ok_after_n = 0usize;
        let mut stale_ok_n = 0usize;

        for (row_i, line) in all_lines.iter().enumerate() {
            let p: Vec<&str> = line.split('\t').collect();
            let edit_id = p[0];
            let z_old = p[2]; let z_new = p[3]; let nbr_z = p[6];
            let old_stmt = unescape_tsv(p[7]); let new_stmt = unescape_tsv(p[8]);
            let q_dir = unescape_tsv(p[9]); let q_nbr = unescape_tsv(p[11]);

            let (st, en) = sec_spans[row_i];
            let old_t = ink.encode(&format!(" {old_stmt}"), false);
            let new_t = ink.encode(&format!(" {new_stmt}"), false);
            let stmt_pos = find_subslice(&base_toks[st..en], &old_t).unwrap() + st;
            let rel_diff = (0..old_t.len()).find(|&k| old_t[k] != new_t[k]).unwrap();
            let p_start = stmt_pos + rel_diff;

            let qd_t = ink.encode(&format!("\nQuestion: {q_dir}<|end_message|><|message_model|><|content_text|>"), true);
            let qn_t = ink.encode(&format!("\nQuestion: {q_nbr}<|end_message|><|message_model|><|content_text|>"), true);

            // Baseline before edit: exact neighbor prediction before edit (to measure causal neighbor flips!)
            let (pn_before, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qn_t), softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);
            if row_i < 30 {
                let (ps0, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t), softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);
                if ps0 == zone_id[z_old] { stale_ok_n += 1; }
            }

            let orig_sec = ink.read_global_kv_f32(s_mono, st, en).unwrap();
            let win_s = st.saturating_sub(512);
            let mut loc_toks: Vec<u32> = Vec::new();
            let bos_len = if win_s > sys_toks.len() {
                loc_toks.extend_from_slice(&sys_toks);
                sys_toks.len()
            } else { 0 };
            loc_toks.extend_from_slice(&base_toks[win_s..en]);
            let loc_p_start = bos_len + (p_start - win_s);
            let loc_st = bos_len + (st - win_s);

            // Clock 2: t_edit = tokenize + compile local 512+sec window + synchronized blit install!
            let t_e0 = Instant::now();
            let _re_tok = ink.encode(&format!(" {new_stmt}"), false);
            loc_toks[loc_p_start] = new_t[rel_diff];
            let s_loc = ink.new_session(ctx_small).unwrap();
            ink.switch(s_loc).unwrap();
            ink.prefill(&loc_toks).unwrap();
            // Clock 1: t_install = synchronized Metal GPU blit + fence!
            let t_i0 = Instant::now();
            ink.patch_global_kv_offset(s_loc, s_mono, 0xFF, 3, loc_st, st, en - st).unwrap();
            let ti_ms = t_i0.elapsed().as_secs_f64() * 1000.0;
            let te_ms = t_e0.elapsed().as_secs_f64() * 1000.0;

            // Clock 3: t_useful = t_edit + first correct query readout!
            let t_u0 = Instant::now();
            let lg_d = eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qd_t);
            let tu_ms = te_ms + t_u0.elapsed().as_secs_f64() * 1000.0;
            let (pd, _, _, md) = score_cands(&lg_d, softcap, &zone_cands, zone_id[z_old], zone_id[z_new]);

            let (pn_after, _, _, _) = score_cands(&eval_ext_logits(&mut ink, s_mono, ctx_32k, doc_len, &qn_t), softcap, &zone_cands, zone_id[nbr_z], zone_id[nbr_z]);

            ink.write_global_kv_f32(s_mono, st, en, &orig_sec).unwrap();
            ink.switch(home).unwrap();
            ink.drop_session(s_loc).unwrap();

            let d_ok = pd == zone_id[z_new];
            let n_flip = pn_after != pn_before;
            let n_ok = pn_after == zone_id[nbr_z];
            if d_ok { dir_ok_n += 1; }
            if md > 0.0 { dir_mpos_n += 1; }
            if n_flip { nbr_flip_n += 1; }
            if n_ok { nbr_ok_after_n += 1; }
            ti_all.push(ti_ms); te_all.push(te_ms); tu_all.push(tu_ms);

            out_lines.push(format!(
                "{{\"edit_id\":\"{edit_id}\",\"pos\":{p_start},\"dir_ok\":{d_ok},\"dir_m\":{md:.3},\"nbr_flip\":{n_flip},\"nbr_ok\":{n_ok},\"t_inst\":{ti_ms:.4},\"t_edit\":{te_ms:.2},\"t_useful\":{tu_ms:.2}}}"
            ));
            if (row_i + 1) % 50 == 0 || row_i + 1 == 300 {
                eprintln!(
                    "  [Part 3F 300-Edit Confirm] {}/300 ({:.1}s) | dir={}/{} ({:.1}%) m>0={}/{} | nbr_flips={}/{} | t_inst={:.3}ms t_edit={:.1}ms",
                    row_i + 1, t_start.elapsed().as_secs_f64(), dir_ok_n, row_i + 1, 100.0 * dir_ok_n as f64 / (row_i + 1) as f64, dir_mpos_n, row_i + 1, nbr_flip_n, row_i + 1, ti_ms, te_ms
                );
            }
        }
        ink.switch(home).unwrap();
        ink.drop_session(s_mono).unwrap();

        ti_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        te_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        tu_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut f = File::create(Path::new(data_dir).join("m2_part3f_confirm300.jsonl")).unwrap();
        for l in &out_lines { writeln!(f, "{l}").unwrap(); }
        let summary = format!(
            "{{\n  \"doc_len_tokens\": {doc_len},\n  \"n_edits\": 300,\n  \"t_prefill_32k_ms\": {:.2},\n  \"stale_check_30\": {stale_ok_n},\n  \"dir_ok\": {dir_ok_n},\n  \"dir_acc\": {:.4},\n  \"dir_margin_pos\": {dir_mpos_n},\n  \"nbr_causal_flips\": {nbr_flip_n},\n  \"nbr_ok_after\": {nbr_ok_after_n},\n  \"t_install_ms\": {{\"p50\": {:.4}, \"p95\": {:.4}, \"max\": {:.4}}},\n  \"t_edit_ms\": {{\"p50\": {:.2}, \"p95\": {:.2}, \"max\": {:.2}}},\n  \"t_useful_ms\": {{\"p50\": {:.2}, \"p95\": {:.2}, \"max\": {:.2}}},\n  \"speedup_install_vs_prefill_x\": {:.1},\n  \"speedup_edit_vs_prefill_x\": {:.1}\n}}\n",
            t_prefill_ms, dir_ok_n as f64 / 300.0,
            percentile(&ti_all, 0.50), percentile(&ti_all, 0.95), *ti_all.last().unwrap(),
            percentile(&te_all, 0.50), percentile(&te_all, 0.95), *te_all.last().unwrap(),
            percentile(&tu_all, 0.50), percentile(&tu_all, 0.95), *tu_all.last().unwrap(),
            t_prefill_ms / percentile(&ti_all, 0.50).max(1e-6),
            t_prefill_ms / percentile(&te_all, 0.50).max(1e-6),
        );
        std::fs::write(Path::new(data_dir).join("m2_part3f_confirm300_summary.json"), summary).unwrap();
    }

    eprintln!("\n[H-M2 + H-M2C COMPLETE] Total elapsed: {:.1}s", t_start.elapsed().as_secs_f64());
}
