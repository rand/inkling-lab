# Active Virtual KV OS v3 (`DOC-355`): Circuit-Guided Neural RAM Compression

Companion reproducibility bundle for **"Shrinking Neural RAM Without Breaking How the Model Reads It"** (`active-virtual-kv-os-v3`).

## What Is Inside

- `receipts/`: 21 raw JSON measurement receipts covering:
  - **Lab 1 (`doc355_causal_kv_lab_receipt.json`)**: Exact $2^8 = 256$ subset Shapley and Mobius attribution across all 8 Global-NoPE KV slots on 4-bit `Inkling-2-Mini` (Apple M5 Max Metal 4).
  - **Lab 2 (`doc355_causal_kv_lab_receipt.json`)**: Cross-page neural causal interferometry across 5 slot masks on orthogonal vs. contradictory page pairs.
  - **Lab 3 v2 (`doc355_override_lab3_v2_receipt.json`)**: Append-only positive-softmax override sweep ($\Delta b \in [0, +10]$) and `3:1` GQA query geometry diagnostics.
  - **Full Compression Ladder & Controls (`step0_*_receipt.json`, `spanmerge_*_receipt.json`)**: Uncompressed `ZRK3_Fixed Q8`, `Full Q4`, zero-shot `MeanPool32` & `SurpSpan48`, and trained `v6`, `v7`, `v7b`, `v8`, and `v8b` models (with matched `policy`-bias and `noPass0` ablations) across LivingBench-Phlo, H-M5b warm-prefix escalation, D3 512..8K long context, Suite 4A Mounted IFEval, and Suite 4B Forced-Mount Contamination.
- `scripts/`:
  - `verify_doc355_claims.py`: Mechanical zero-GPU verifier checking every table number, Shapley identity, causal delta, and private-path invariant against `receipts/`.
  - `spanmerge_v7b_lib.py`, `spanmerge_v8_lib.py`, `run_doc355_spanmerge_v8_gb10.py`, `test_spanmerge_v8_unit.py`: Training library, agglomerative equal-information span partitioning, GB10 trainer, and unit tests.
  - `doc355_causal_kv_lab.rs`, `doc355_override_lab3_fix.rs`, `doc355_v7_eval_metal.rs`: Apple M5 Max Metal 4 causal lab and 4-suite evaluator sources.
- `generate_figures.py`: Generates all 6 dual-theme (dark and bone-print light) SVGs directly from `receipts/`.
- `REPRODUCE.md`: Step-by-step verification and hardware reproduction commands.
- `SHA256SUMS.txt`: Cryptographic checksums for all bundled scripts, receipts, docs, and generated SVGs.

## Frozen Rate-Distortion Frontier (4-Bit M5 Max Metal 4, `0.00e0` Parity)

| Variant | Size (LB) | Unpad / Paged | LivingBench | H-M5b | D3 (`8K KL`) | Suite 4A | Suite 4B Contam |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot MeanPool32 | 18.6 MiB | 10.03x / 12.04x | 3/60 | 0/96 | N/A | 0/32 | 0/32 |
| `v8` (`InfoPartition-248`) | 18.0 MiB | 10.35x / 12.43x | 45/60 (`pol 30`) | 93/96 | 125/128 (`9.0e-4`) | 19/32 (`pol 12`) | 0/32 |
| **`v8b` (`InfoPartition-408`)** | **29.6 MiB** | **6.29x / 7.55x** | **52/60** (`pol 48`) | **94/96** | **128/128** (`6.3e-4`) | **25/32** (`pol 18`) | **0/32** |
| Full `Q4_0` (unmerged) | 103.1 MiB | 1.81x / 2.17x | 58/60 | 70/96 | N/A | 27/32 | 0/32 |
| Uncompressed `ZRK3_Fixed Q8` | 186.1 MiB | 1.00x / 1.00x | 57/60 | 73/96 | 128/128 (`6.5e-3`) | 25/32 | 0/32 |
