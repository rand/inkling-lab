# Mounting Pre-Compiled Memory Into NoPE Attention (`mutable-zrk-ram-and-multiplex`)

Reproducible Rust/Metal 4 runners, Python verifiers, figure generator, raw JSON receipts, and SHA-256 verification manifest for **[Mounting Pre-Compiled Memory Into NoPE Attention](https://nulldivide.com/research/mutable-zrk-ram-and-multiplex)** (`H-A3` / `H-M2` / `H-M2C` / `H-M4` / `H-M5a` / `H-M5c` / `H-M5e` / `H-M6a` / `H-M6f` / `H-M6g`, `$0` local Apple M5 Max on `Inkling-2-Mini-Q4_K_M`).

## Headline Audited Results

1. **H-M6g EOS-Echo Physics Fix, Sealed 4-Regime Verification & `Cartridges++`-Style `IFEval` (`$0` local M5 Max, 3,280 traces across `m6g_stage1_ablation_receipt.json`, `m6g_stage1b_factorial_receipt.json`, `m6g_stage2_sealed_raw_endmsg_p25_d10_receipt.json`):**
   - **Stage 1 + 1B Causal Mechanism (`N=80` `LivingBench-Phlo`, selection seed `600000`):** Unmounting pages right after prefill (`ZRK3_raw_p2.5_unmount`) collapses accuracy to **`4/60`** (identical to `Base_NoMem`) and clamping decode mass to `rho_max = 0.35` collapses to **`17/60`**, proving Inkling reads external KV continuously during decode with `p_mem > 0.35` on copying heads. In the `2 x 2` framing factorial at `b = +2.5`, appending `<|end_message|>` while keeping `[Source:...]` intact (`ZRK3_raw_endmsg_b2.5`) slashes echoes **`43/60 -> 4/60 (-91%)`** and cap-256 loops **`12/80 -> 0/80 (-100%)`**, while stripping `[Source:...]` consistently loses 3 to 4 recall points (`55-56/60`). Combining `<|end_message|>` with prefill/decode bias decoupling (`raw_endmsg_p2.5_d1.0`: `b_pre = +2.5` for prefill & token-0 logits, `b_dec = +1.0` from token 1 onward in ~400 ns with zero `.metal` changes) hit `60/60` on the in-sample selection seed and was locked with zero further tuning for Stage 2.
   - **Stage 2 Suite 1 (`LivingBench-Phlo` 6-Arm Symmetric ABAB, fresh seed `700000`, `N=80`, `decode_256`, `0.0e0` warm-prefix parity):** `ZRK3_SparseLex_Fixed` cuts echoes **`37/60 -> 1/60`**, cap hits **`15/80 -> 1/80`**, and tokens **`108.8 -> 56.9`**, reversing the earlier E2E loss into a statistically significant total wall-clock win over `TextRAG_SparseLex`: **`1,100.2 vs 1,236.6 ms`** (**`-136.4 ms`**, 95% CI `[-214.2, -53.1 ms]`; **`-181.8 ms`** on MEM60, `1,290.7 vs 1,472.5 ms`, 95% CI `[-294.4, -67.7 ms]`, winning `48/60` memory and `60/80` overall items; TTFT **`218.2 vs 340.6 ms`** = `-122.4 ms`, `[-142.3, -103.9 ms]`), amortizing the `12.20 s` compile pass in **`67.1` memory / `89.4` mixed queries** on multi-sentence prose QA on M5 Max. `ZRK3_DenseL5_Fixed` mirrors this with **`-129.8 ms`** E2E (`[-204.9, -53.1 ms]`). Honest accuracy caveat: sealed `MEM60` landed at **`57/60`** (`[86.3, 98.3%]`) vs **`59/60`** (`[91.1, 99.7%]`) on `TextRAG_SparseLex` and `Old_b2.5` (discordant `+0, -2`, McNemar `p = 0.50`, underpowered at `N=60`; misses: `bt_cur_05` shared grader synonym quirk, `bt_aud_06` ZRK3-wide conflation, `qa_16` secondary-number drop also observed at `b = 1.0/0.0` in Stage 1; exact `20/20` Unrel, `0.000000` KL).
   - **Stage 2 Suite 2 (`H-M5b` Warm-Prefix `s_f1`, `N=96`, `max_new=64`, 3-Arm ABAB, post-routing E2E):** Cap-64 loops drop **`50/96 -> 5/96 (-90%)`**, clean EM-with-EOS rises **`41/96 -> 73/96`**, and post-routing E2E falls **`721.6 -> 278.1 ms`** (vs `297.6 ms` `TextRAG_WarmF1`), **while legacy line-1 exact match regresses `82/96 (85.4%) -> 73/96 (76.0%)` vs `96/96 (100%)` on `TextRAG_WarmF1`** (discordant `+8, -17`: Gist `+2, -8` `42->36/48` where `6/8` looped in Old; Verbatim `+6, -9` `40->37/48` with `45/48` contains, including **2 safety refusals**, **3 `build_digest=` prefixes**, and **3 newly introduced cap-64 loops** caused at token 0 by `<|end_message|>` at `b_pre = +2.5`).
   - **Stage 2 Suite 3 (`D3` Long-Context `512..8,192`, `N=128`, `K=4` oracle gold):** `BayesLogPi_Fixed` holds **`128/128`** external recall and **`128/128`** live-window recall while eliminating all cap-16 spillovers (**`24/128 -> 0/128`**), **while missing the pre-registered `<= 0.005` 8K KL bar** (`0.00648` vs `0.00144` Old, 1.45x to 4.5x higher across `121/128` episodes due to `<|end_message|>` keys coupling with the turn boundary at `b_pre = +2.5`).
   - **Stage 2 Suite 4A & 4B (`Cartridges++`-Style Mounted `IFEval` & Forced-Mount Contamination, `N=64`, `max_new=160`):**
     - **Part A (`N=32`, `K=2` relevant pages):** `ZRK3_Fixed` scores **`25/32 (78.1%)`** (`26/32` constraint, `31/32` fact) vs `23/32 (71.9%)` `Old_b2.5` and **`30/32 (93.8%)`** `TextRAG_SparseLex`, passing `24/24` structural constraints (`23/24` both) across 6 families while failing `all_caps_short` (`1/4`, lowercase `[Source:...]` bleed) and `word_cap_15` (`1/4`, 20 to 27 words) and running **`+35.9 ms` slower E2E** (`1,061.9 vs 1,026.0 ms`) from `+37%` token verbosity (`53.0 vs 38.7`).
     - **Part B (`N=32`, `K=2` irrelevant pages force-mounted):** `ZRK3_Fixed` cuts contamination **`8/32 (25.0%) -> 0/32 (0.0%)`** (McNemar `8-0`, `p = 0.0078`, Wilson 95% upper bound `<= 10.7%`; `31/32` task pass, `8/8` format pass), with **43% lower first-token KL** than `TextRAG_ForcedMount` (`0.2569 vs 0.4539`) and **1.61x faster E2E** (`573.7 vs 921.0 ms`). `TextRAG_ForcedMount` scored `0/32` on the narrow keyword list (`8/32` natural-language topic mentions on manual trace inspection vs `0/32` on `ZRK3_Fixed`).

2. **Pre-Fix Unified Symmetric 8-Arm `LivingBench-Phlo` (`N=80`, `decode_256`, `receipts/m6f_v53_8arm_livingbench_8arm_q4km_receipt.json`, shared identically with `loopsynapse-two-tier-memory`):**
   - Holding sparse routing equal (`eff_lex_thr_lb = 39.40`, `-50.33 ms` warm prefix `0.0e0` parity), `Pure_Tier2_ZRK3_SparseLex` (`206.28 ms`) beats `TextRAG_SparseLex` (`316.70 ms`) by **`1.535x` TTFT** (`-110.42 ms`, `[-124.55, -94.29]`; **`1.657x`** on MEM60), matching dense Layer-5 (`1.279x` total / `1.548x` `excl_qcap`, router swap explains `98.2%` of L5 gap), before `H-M6g` fixed the `12/80` EOS echoing E2E reversal (`1,888 vs 1,189 ms`).

3. **D2 Payload-Intact vs. Syntactic-Glue-Drop Control & Orthogonal Delimiter Split (`N=48`, `max_new=64`, cold `F1`, `receipts/d2_payload_vs_glue_receipt.json` & `receipts/d2_delimiter_split_receipt.json`):**
   - `QueryBlind_ZRK3_Mini_M32` (`M=32.0`) erases payload (`1/48` hex intact -> `0/48`).
   - `Drop_Eq_Only` (`=`) holds `45/48 (93.8%)` (`p = 0.50`); `Drop_Hyphens_Only` (`-,-`) falls to `28/48 (58.3%)` (`p = 4e-6`); **`Drop_Semicolon_Only` (`;`, 1 closing stop token)** crashes exact match to **`8/48 (16.7%)`** (`39-0` vs Full `p = 3.6e-12` & `37-0` vs `=` `p = 1.5e-11`) while `contains` stays **`48/48 (100.0%)`** via **`35/48`** cap loops.
   - `Oracle_Payload_Plus_Local_PM2_Glue` (`M=12.5`, `-81%` chunk tokens) restores `47/48 (97.9%)`; `Oracle_Entity_Plus_Payload_PM2_Glue` (`M=15.3`) hits `48/48 (100.0%)` with `0/48` caps.

4. **D3 Long-Context Disjoint Mounting & Companion Tracks (`H-A3` / `H-M2` / `H-M2C` / `H-M4` / `H-M5a` / `H-M5c`):**
   - `D3` `512..8,192` (`d3_tail_realloc.json`): `BayesLogPi` holds `128/128` (`KL 0.0361 -> 0.00144`) vs `SinkRealloc` `0/128` and uncalibrated `TailRealloc` (`0 -> 75.0%`, `KL 0.1080`).
   - `H-M2` Part 2 & 3F: K/V (`orc_v_only` `40/40` direct / `0/10` deductive vs `orc_k_only` `0/40` / `10/10`) and Core/Coda double dissociation; 300-edit 30.9K RAM lands at `222/300 (74.0%)` decaying to `54.4%` at `25-32K` -> superseded by disjoint `ZRK3` page-table swaps.
   - `H-M2C`: `U = P diag(C_3^42, I_2) P^T` (`tr(U)=2`, 44-dim DC + 84-dim rotating) hits `45/60 (75.0%)` aligned vs `pure_R120_V_only` `2/60 (3.3%)`, dominated by `q3_3x_separate` (`100%` aligned and independent at `0.57x` FP16 bytes).
   - `H-M4` / `H-M5a` / `H-M5c`: local `<= 32`-page prefetch negative on M5 Max; `rho_max = 0.05` shock bound holds `0 / 307,200` violations; warm CPU descriptor writes (`41-420 ns`) separated from cold APFS (`0.037-1.742 ms`, `~5 ms` NVMe) and decode (`13.1-15.4 ms/tok`); uncapped `test300` hits `98.1%` conditional utilization.

## Bundle Layout

```text
mutable-zrk-ram-and-multiplex/
  README.md
  REPRODUCE.md
  SHA256SUMS.txt
  scripts/
    m6g_stage1_ablation.rs             # H-M6g Stage 1: 11-arm physics ablation (N=80)
    m6g_stage1b_factorial.rs           # H-M6g Stage 1B: 8-arm 2x2 framing + decode-bias sweep
    m6g_stage2_sealed_eval.rs          # H-M6g Stage 2: 4-regime sealed eval (LB, H-M5b, D3, IFEval)
    build_mounted_ifeval_64.py         # Deterministic zero-LLM-judge N=64 IFEval/Contam builder
    generate_figures.py                # Portable dual-theme SVG figure generator reading receipts/
    m6f_unified_8arm_bench.rs          # Unified symmetric 8-arm LivingBench-Phlo runner
    m6a_d1_symmetric_bench.rs          # Initial symmetric 5-arm LivingBench-Phlo + v4 H-M5b runner
    m6a_d2_payload_vs_glue.rs          # 7-arm D2 payload-intact vs syntactic-glue-drop runner
    m6f_d2_delimiter_split.rs          # 6-arm D2 orthogonal delimiter split ('=', '-,-', ';') runner
    m6a_d3_tail_realloc.rs             # D3 long-context 512..8192 BayesLogPi vs TailRealloc runner
    m2_m2c_runner/src/main.rs          # H-M2 localization/300-edit + H-M2C Z_3 multiplex runner
    zrk_n2_lib.py                      # Patched N2 grading and single-sink LSE reference library
    test_n2_grader_fixes.py            # Adversarial unit test suite (5/5 passing, 0/120 leaks)
  receipts/
    m6g_record.json                    # H-M6g pre-registration, kill-bar outcomes & cross-family audit
    m6g_caps.json                      # H-M6g invariants & scope caps
    m6g_mounted_ifeval_64.jsonl        # Deterministic N=64 Mounted-IFEval & Contamination benchmark
    m6g_stage1_ablation_receipt.json   # H-M6g Stage 1 11-arm receipt
    m6g_stage1b_factorial_receipt.json # H-M6g Stage 1B 2x2 framing factorial receipt
    m6g_stage2_sealed_raw_endmsg_p25_d10_receipt.json # H-M6g Stage 2 4-regime sealed receipt
    m6f_v53_8arm_livingbench_8arm_q4km_receipt.json   # Canonical pre-fix 8-arm LivingBench receipt
    m6f_v53_8arm_symmetric_8arm_q4km_receipt.json     # Full calibration + 8-arm wrapper receipt
    d1_symmetric_receipt.json          # Initial 5-arm LivingBench-Phlo + v4 H-M5b receipt
    d2_payload_vs_glue_receipt.json    # D2 7-arm causal control receipt
    d2_delimiter_split_receipt.json    # D2 6-arm orthogonal delimiter split receipt
    caps.json                          # Hard invariants C1..C5 & registered SORRY caps S1..S3
    d3_tail_realloc.json               # D3 512..8192 merger receipt
    m2_part3f_confirm300_summary.json  # H-M2 300-edit 3-clock confirmation summary
    m4_prefetch_and_reveal_receipt.json # H-M4a/M4b forecasting, contention & shock-bound receipt
    m1_zrk3_parity_and_bench.json      # H-M5a ZRK3 parity, warm/cold mount & decode receipt
    m4_test300_uncapped_b4.json        # H-M5c uncapped 512-tok test300 diagnostic receipt
    h_a2_clean_rescore_receipt.json    # Patched H-A2 offline re-score receipt (tracks DOC-319)
    track3a_ceiling/record.json        # H-A3 / H-COST measured pre-registration manifest
```

## Documented Boundaries

1. `raw_endmsg_p2.5_d1.0` amortizes end-to-end on static multi-sentence prose QA (`LivingBench-Phlo`, `~67` memory / `~89` mixed queries on M5 Max), not on short constrained prompts (`Suite 4A`, `+35.9 ms` slower E2E) or cold single-query histories.
2. Sealed `LivingBench-Phlo` scored `57/60` vs `59/60` raw text on a single fresh seed (`p = 0.50`, no parity claim), strict `H-M5b` warm-prefix exact match dropped `82/96 -> 73/96` vs `96/96` raw text (2 token-0 digest refusals), `D3` `8K` live KL (`0.00648`) missed the pre-registered `<= 0.005` bar, and mounted `IFEval` (`25/32` vs `30/32`) still exhibits lowercase `[Source:...]` bleed on `all_caps_short` and verbosity on `word_cap_15`.
3. `TailRealloc` `tau_0` calibration and `Q4`/`Q3` `.zrk3` compression (~2x further byte reduction) remain future engineering directions outside this note.
