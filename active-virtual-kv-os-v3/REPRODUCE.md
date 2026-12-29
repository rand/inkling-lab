# Reproducing `active-virtual-kv-os-v3` (DOC-355)

Every empirical number, paired control, figure, and table in the write-up is verified mechanically from the bundled raw JSON receipts in `receipts/`.

## 1. Zero-GPU Mechanical Verification (Receipts & Figures)

From the bundle root directory:

```bash
# 1. Verify SHA-256 integrity of all bundled scripts, receipts, and figures
shasum -a 256 -c SHA256SUMS.txt

# 2. Mechanically verify every table number, Shapley identity, causal delta, and claim
python3 scripts/verify_doc355_claims.py

# 3. Regenerate all 6 dual-theme (dark & bone-print light) SVGs directly from receipts/
DOC355_RECEIPT_DIR=./receipts DOC355_OUT_DIR=./figures python3 generate_figures.py

# 4. Syntax-check and unit-test the SpanMerge-AM v8/v8b library
python3 -m py_compile scripts/spanmerge_v7b_lib.py scripts/spanmerge_v8_lib.py scripts/run_doc355_spanmerge_v8_gb10.py scripts/verify_doc355_claims.py
python3 scripts/test_spanmerge_v8_unit.py
```

## 2. Full Hardware Reproduction ($0 Local Compute)

### A. Causal KV Super-Lab (Apple Silicon Metal 4, 4-bit `Inkling-2-Mini-Q4_K_M.gguf`)
- `scripts/doc355_causal_kv_lab.rs`: Runs Lab 1 (exact $2^8 = 256$ subset Shapley & Mobius decomposition across all 8 Global-NoPE slots) and Lab 2 (M7 Neural Causal Interferometry across orthogonal vs. contradictory page pairs).
- `scripts/doc355_override_lab3_fix.rs`: Runs Lab 3 v2 (append-only positive-softmax override sweep $\Delta b \in [0, +10]$ and GQA `3:1` query geometry diagnostics).

Set `PHLO_MODEL_PATH` to your local `Inkling-2-Mini-Q4_K_M.gguf` checkpoint before compiling and running against the Metal 4 inference crate.

### B. Training `SpanMerge-AM v8` & `v8b` (NVIDIA Blackwell GB10 / CUDA)
- Uses the frozen `Inkling-2-Mini-Prime` BF16 checkpoint (downloaded via `--hf-hub-dir`) and caches chunk hidden states on NVMe LRU (`< 1 GiB` host RAM):

```bash
# v8 (InfoPartition-248, 10.35x unpadded / 12.43x paged Q4_0)
python3 scripts/run_doc355_spanmerge_v8_gb10.py \
  --data-dir ./data \
  --out-dir ./out_v8 \
  --m-body-per-slot 62,4,4,62,22,22,22,34 \
  --m-closure 2 --info-alpha 0.25 --info-beta 1.5 --width-penalty 0.12 \
  --train-steps 2200 --batch-size 4 --lr 1.2e-3 --max-ans-toks 96 \
  --tech-sample-weight 2.5 --tag spanmerge_v8_infopartition248

# v8b (InfoPartition-408, 6.29x unpadded / 7.55x paged Q4_0)
python3 scripts/run_doc355_spanmerge_v8_gb10.py \
  --data-dir ./data \
  --out-dir ./out_v8b \
  --m-body-per-slot 62,10,10,62,62,62,62,62 \
  --m-closure 2 --info-alpha 0.25 --info-beta 1.5 --width-penalty 0.12 \
  --train-steps 2200 --batch-size 4 --lr 1.2e-3 --max-ans-toks 96 \
  --tech-sample-weight 2.5 --min-unpadded-ratio 6.0 --tag spanmerge_v8b_infopartition408
```

### C. Live 4-Bit Metal 4 Evaluation (`scripts/doc355_v7_eval_metal.rs`)
Evaluates exported compressed `.safetensors` banks across all four sealed suites (LivingBench-Phlo, H-M5b warm-prefix escalation, D3 512..8K long-context, Suite 4A Mounted IFEval, and Suite 4B Forced-Mount Contamination) under both `--bias-mode learned` and matched `--bias-mode policy` controls, enforcing the `0.00e0` per-slot Metal 4 parity gate before scoring.
