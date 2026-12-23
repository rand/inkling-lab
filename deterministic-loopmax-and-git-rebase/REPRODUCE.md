# Reproduction Guide (`deterministic-loopmax-and-git-rebase`)

## 1. Zero-GPU Verification of All Theorems, Receipts, and Figures (< 2 seconds)

```bash
python3 scripts/verify_doc358_claims.py
python3 generate_figures.py
shasum -a 256 -c SHA256SUMS.txt
```

## 2. Phase A + B: Blackwell `sm_121` Triton TBIK v6 (`Looped-Qwen4-35B-A3B-FP8`)

Requirements: CUDA 13.0+, PyTorch 2.6+, Triton 3.8+, `transformers` with Qwen4 MoE support, and local Hugging Face snapshots of `Qwen/Qwen4-35B-A3B-FP8` and `sliderforthewin/Looped-Qwen4-35B-A3B` (`ckpt_best_alesha_v3.safetensors`).

```bash
export HF_HUB_CACHE=/path/to/huggingface/hub
export LOOPED_QWEN4_ENGINE_DIR=/path/to/looped_qwen4_engine_dir

# Optional forensic submodule bisection (reproduces the grouped hc_norm isolation)
python3 scripts/probe_doc358_first_diff.py

# Full Stage 0A/0B + Phase A (K=1..15) + Phase B (n=12, 128 tok/prompt)
python3 scripts/run_doc358_tbik_v6.py \
  --out-dir ./out_tbik_v6 \
  --num-prompts 12 \
  --max-new-tokens 128 \
  --require-bit-exact
```

## 3. Phase C: Apple Silicon M5 Max Metal 4 Unified Batch-Invariant Git-Rebase

Requirements: Apple Silicon Mac (M5 Max tested, 128 GB unified RAM), Rust toolchain, `Inkling-2-Mini-Q4_K_M.gguf`, and the `inkling` Metal 4 runtime crate with `.zrk3` paged KV support.

```bash
# Greedy T=0 unified batch-invariant (t=1..8)
PHLO_MODEL_PATH=./models/Inkling-2-Mini-Q4_K_M.gguf \
PHLO_SCRATCH_DIR=/path/to/livingbench_corpus_parent \
PHLO_OUT_DIR=./out_phase_c \
PHLO_TEMP=0.0 \
PHLO_OUT_NAME=doc358_phase_c_v3_unified_bi_receipt.json \
  cargo run --release --bin doc358_phase_c_v3_unified_bi

# Stochastic T=0.6 exact maximal-coupling unified batch-invariant
PHLO_MODEL_PATH=./models/Inkling-2-Mini-Q4_K_M.gguf \
PHLO_SCRATCH_DIR=/path/to/livingbench_corpus_parent \
PHLO_OUT_DIR=./out_phase_c \
PHLO_TEMP=0.6 \
PHLO_OUT_NAME=doc358_phase_c_v3_stochastic_receipt.json \
  cargo run --release --bin doc358_phase_c_v3_unified_bi
```
