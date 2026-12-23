# How One Rounding Bit Breaks Speculative Decoding

Reproducibility bundle for [How One Rounding Bit Breaks Speculative Decoding](https://nulldivide.com/research/deterministic-loopmax-and-git-rebase) (`deterministic-loopmax-and-git-rebase`, `DOC-358`).

## Headline Verified Findings

1. **Exact Two-Stage LoopMax Theorem (`scripts/verify_doc358_claims.py`):** Conditioning Stage-2 acceptance ratios on Stage-1 acceptance provenance (`p/q` vs. `p/s`) distorts a uniform `[0.5, 0.5]` target to `[5/18, 13/18] = [0.277778, 0.722222]` (0.2222 TV distortion). Always verifying unconditionally against the Stage-1 marginal `s` recovers exact `[0.5, 0.5]` with zero distortion.
2. **NVIDIA GB10 Bit-Exact 72-Visit Verification (`TBIK v6`, 35B `Looped-Qwen4-35B-A3B-FP8`):**
   - Forensic submodule bisection (`scripts/probe_doc358_first_diff.py`, `receipts/probe_doc358_first_diff_gb10.log`) isolated the earliest batch-invariance divergences across `B in {2, 3, 4, 8}` (`4.88e-4` to `3.91e-3` BF16 diffs in `L05.ahc`, `L06.ahc`, `L07.mhc`, and `L20.mhc`) to PyTorch's eager `mean(-1)` reduction-tree switch inside grouped hyper-connection RMSNorm (`hc_norm`).
   - Replacing it with a 30-line (12-line inner body) 1-CTA-per-`(row, group)` Triton kernel (`_tbik_grouped_rmsnorm_kernel`) closed **Phase A to exact `0.000000` max logit diff (`KL=0.000000`, `100%` argmax) across all 72 visits for every `K in {1, 2, 3, 5, 7, 15}`** on both `tbik_no_exp` and `tbik_full`.
   - **Phase B (`n=12` held-out prompts, `128` tokens/prompt, `tbik_no_exp`):**
     - `MTP K=5 TBIK`: **`17.700 tok/s`** geomean (`18.362` median), **`12/12` (`100.0%`) bit-exact** against its batch-invariant `T=3` baseline (`2.130x` geomean / `2.239x` median vs. `T3_tbik` `8.311 tok/s`; **`1.822x` geomean / `1.920x` median vs. unpatched `T3_raw` `9.714 tok/s`**; `1.179x` vs. `T1_tbik` `15.017 tok/s`; `1.140x` vs. cross-run `T1_raw` `15.521 tok/s`).
     - `Shared28 K=3 TBIK`: **`10.639 tok/s`** geomean (`94.5%` acceptance), **`12/12` (`100.0%`) bit-exact** (`1.280x` vs. `T3_tbik`; `1.095x` vs. `T3_raw`).
     - `MTP K=5 Raw`: `19.285 tok/s` geomean (`1.985x` vs. `T3_raw`), only **`2/12` (`16.7%`) exact**. Full bit-exactness costs an **8.2%** end-to-end throughput tax relative to non-exact raw speculation.
3. **Cross-Hardware Batch Invariance & Maximal-Coupling Reasoning Rebase (Apple M5 Max Metal 4, 4-bit `Inkling-2-Mini`, `320`-tok briefs, `48` prompts):**
   - Mixing FP32 `step()` and FP16 block verification caps unchanged-context (`E0a`) prefix reuse at `34.1%` (`B=8`) to `45.2%` (`B=32`) and `1/10` exact match.
   - Unifying single-token decode (`B=1`) and parallel check (`B=8`) onto one `0.000000`-invariant Metal 4 operator yields **`48/48` (`100%`) bit-exact greedy match and `0/48` stale values**, with **`3.20x` greedy / `3.32x` stochastic (`tau=0.6`) speedup vs. unified cold decode** (and **`1.98x` vs. faster mixed FP32 cold decode**) on `E0a` (`100.0%` reuse).
   - Active-memory edits (`E0b`, `E1-E3`) obey the truncated geometric maximal-coupling reuse law $E[\min(\mathrm{Geom}(\overline{\mathrm{TV}})-1, L)]/L$ (`1.09 pp` MAE across all four non-zero-TV regimes; `2.01 pp` max on `E2`; `0.02 pp` on `E1`), showing why co-mounted distractor swaps (`E0b`, `TV = 0.0603`, `5.4%` reuse, `1.00x`) motivate selective memory mounting.

## Directory Layout

- `receipts/`: Raw JSON/JSONL receipts and diagnostic logs from NVIDIA GB10, RTX PRO 6000 (`v5` diagnostic), and Apple M5 Max Metal 4.
- `scripts/`: Triton batch-invariant kernels (`tbik_triton.py`), Phase A+B runner (`run_doc358_tbik_v6.py`), forensic bisector (`probe_doc358_first_diff.py`), Phase C Metal 4 evaluators (`doc358_phase_c_*.rs`), and offline claim/receipt verifier (`verify_doc358_claims.py`).
- `figures/`: Dual-theme (dark and bone-print light) publication SVGs generated directly from `receipts/`.
- `generate_figures.py`: Receipt-driven SVG generator (`DOC358_OUT_DIR=figures python3 generate_figures.py`).
- `deterministic-loopmax-and-git-rebase.review_gate.json`: Adversarial deep-dive review gate (`SHIPPED`).
- `SHA256SUMS.txt`: Self-contained SHA-256 manifest of all 30 bundled files.
