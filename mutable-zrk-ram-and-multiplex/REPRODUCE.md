# Reproduction Guide (`mutable-zrk-ram-and-multiplex`)

All local Metal 4 benchmarks ran at `$0.00` cloud spend on an Apple M5 Max (`128 GiB` unified RAM, Metal 4) against `thinkingmachines/Inkling-2-Mini-Q4_K_M.gguf` (`17,478,094,048` bytes). Never pass `temperature = 0` to `Inkling-2-Mini` (`LivingBench-Phlo` uses `temp = 0.6, top_p = 0.95, top_k = 40`; `H-M5b` and `D2` use deterministic greedy argmax directly over logits).

## 1. Verify Bundle Integrity

Run inside `mutable-zrk-ram-and-multiplex/`:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

Every script and receipt hash must report `OK`.

## 2. Run the Patched Python Grader Self-Tests (`0/120` Adversarial Leaks)

Requires Python 3.11+ with PyTorch (imported at top level by `scripts/zrk_n2_lib.py`; `scripts/test_n2_grader_fixes.py` is kept bit-exact unmodified to preserve SHA-256 identity with the audited file and loads the local `track1b_n1n2` evaluation suite):

```bash
uv run python -u scripts/test_n2_grader_fixes.py
```

Expected exit code: `0` (all 5 unit suites pass, confirming Unicode math normalization, `*/x/times` scientific notation parsing, concise parenthetical gloss handling, and `0/120` adversarial leaks on empty / `"I do not know."` / boxed / `"not provided"` responses).

## 3. Rust / Metal 4 Benchmark Runners (Apple Silicon)

The Rust binaries (`scripts/m6g_stage1_ablation.rs`, `scripts/m6g_stage1b_factorial.rs`, `scripts/m6g_stage2_sealed_eval.rs`, `scripts/m6f_unified_8arm_bench.rs`, `scripts/m6f_d2_delimiter_split.rs`, `scripts/m6a_d1_symmetric_bench.rs`, `scripts/m6a_d2_payload_vs_glue.rs`, `scripts/m6a_d3_tail_realloc.rs`, and `scripts/m2_m2c_runner/src/main.rs`) compile against the `erisinky` Metal 4 crate (`djkz/erisinky` patched with the disjoint `MemoryBank` kernel in `membank.metal` and `ZRK3` Q8 page-table loader) and take `PHLO_MODEL_PATH`, `PHLO_SCRATCH_DIR`, and `PHLO_OUT_DIR` env vars with relative defaults.

1. **Prerequisite assets:**
   - Local GGUF weights: `~/.inkling/models/Inkling-2-Mini-Q4_K_M.gguf`
   - Compiled `ZRK3` Q8 memory banks for `LivingBench-Phlo` (`66` chunks, `217` pages, `231,161,856` bytes), `H-M5b` (`192` eval + `40` val chunks), and `test300` (`100` docs, `3,200` pages, `3.17 GiB`).

2. **H-M6g EOS-Echo Causal Ablation, Sealed 4-Regime Eval & Mounted `IFEval` (`~3,871 s` total across Stages 1, 1B, 2):**
   ```bash
   python3 scripts/build_mounted_ifeval_64.py
   cargo run --release --bin m6g_stage1_ablation
   cargo run --release --bin m6g_stage1b_factorial
   cargo run --release --bin m6g_stage2_sealed_eval -- --policy raw_endmsg_p2.5_d1.0 --suite all --tag raw_endmsg_p25_d10
   ```
   Runs Stage 1 (11-arm physics ablation, `1,155 s`), Stage 1B (8-arm `2 x 2` framing factorial + decode-bias sweet spot, `816 s`), and Stage 2 sealed multi-regime verification (`1,900 s`: `LivingBench-Phlo` 6-arm ABAB on fresh seed, `H-M5b` warm `s_f1` `N=96`, `D3` `512..8,192` `N=128`, and `Cartridges++`-style Mounted `IFEval` + Borderline Forced-Mount Contamination `N=64` with fail-closed `0/80` & `0/64` Stage 0 grader self-tests).

3. **Pre-Fix Unified Symmetric 8-Arm `LivingBench-Phlo` (Matched Sparse & Dense Routers, `~1,052 s`):**
   ```bash
   cargo run --release --bin m6f_unified_8arm_bench -- --tag v53_8arm
   ```
   Enforces identical warm `CachedSysPrefix` (`lb_sys_parity_diff = 0.0e0`, `-50.33 ms` subsidy), bills zero-alloc `s_qcap` dense L5 capture inside `t0`, applies `eff_lex_thr_lb = 39.40` across all 8 arms (including `Pure_Tier2_ZRK3_SparseLex` and `TextRAG_SparseLex`), runs the `0/80` adversarial grader self-test, and writes `m6f_v53_8arm_livingbench_8arm_q4km_receipt.json`. (The earlier 5-arm + `v4` `H-M5b` counter-check runner is archived as `m6a_d1_symmetric_bench.rs` -> `d1_symmetric_receipt.json`.)

4. **Deliverable 2 (7-Arm Payload-Intact vs. Glue-Drop + 6-Arm Orthogonal Delimiter Split):**
   ```bash
   cargo run --release --bin m6a_d2_payload_vs_glue
   cargo run --release --bin m6f_d2_delimiter_split
   ```
   Evaluates the 7-arm carving sweep (`~224 s` -> `d2_payload_vs_glue_receipt.json`) and the 6-arm orthogonal split isolating `=`, `-,-`, and `;` (`~202.5 s` -> `d2_delimiter_split_receipt.json`) across `N=48` verbatim 12-char hex digests at `max_new = 64` cold `F1`.

5. **Deliverable 3 (Long-Context Disjoint Merger `512..8192`):**
   ```bash
   cargo run --release --bin m6a_d3_tail_realloc
   ```
   Sweeps `pos in {512, 2048, 4096, 8192}` (`N=32` episodes/pos, `K=4` oracle gold included for merger isolation) across `Base_NoMem`, `BayesLogPi`, `SinkRealloc_VSink`, `SinkRealloc_VSinkBos0`, and `TailRealloc` (~`1,318 s` on M5 Max).

6. **Companion Tracks (`H-M2` & `H-M2C`):**
   ```bash
   cargo run --release --manifest-path m2_m2c_runner/Cargo.toml
   ```
   Runs `H-M2` Part 2 K/V & Core/Coda localization (`N=40`), `H-M2` Part 3F 300-edit 30.9K confirmation (logging `t_install`, `t_edit`, `t_useful` separately), `H-M2C` Part 1 pass-sharing (`N=40`), and `H-M2C` Part 4 3-world `Z_3` multiplexing (`N=60` aligned + `30` independent triples, asserting `||U^T U - I||_max < 1e-10`, `||U^3 - I||_max < 1e-10`, and `|tr(U) - 2| < 1e-9`).

## 4. Regenerating Editorial Figures From Receipts

From `mutable-zrk-ram-and-multiplex/`, all 8 dual-theme vector SVGs are generated portably from `receipts/` with zero hardcoded machine paths (override `ZRK_RECEIPTS_DIR` / `ZRK_OUT_DIR` if needed):

```bash
python3 scripts/generate_figures.py
```
