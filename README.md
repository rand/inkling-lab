# inkling-lab

Shared lab repository of reproducible Rust/Metal 4 runners, Python verifiers, figure generators, and verified raw JSON run receipts accompanying Inkling-2-Mini memory and systems research notes on [nulldivide.com/research](https://nulldivide.com/research).

## Experiments

| Directory | Write-Up | Summary |
| :--- | :--- | :--- |
| [`mutable-zrk-ram-and-multiplex/`](mutable-zrk-ram-and-multiplex/) | [Mounting Pre-Compiled Memory Into NoPE Attention](https://nulldivide.com/research/mutable-zrk-ram-and-multiplex) | 4,700+ local Apple M5 Max traces on 4-bit Inkling-2-Mini mapping the real break-even point of quantized Global-NoPE KV pages (`.zrk3`), isolating post-answer EOS echoing and single-semicolon carving cliffs, testing mounted-page IFEval and forced-mount contamination, and contrasting plain page-table swapping against in-place cache surgery, 3-world superposition, and prefetching. |
| [`deterministic-loopmax-and-git-rebase/`](deterministic-loopmax-and-git-rebase/) | [How One Rounding Bit Breaks Speculative Decoding](https://nulldivide.com/research/deterministic-loopmax-and-git-rebase) | Batch-invariant Triton kernels (`TBIK v6`) closing 72-visit speculative verification drift to exact `0.000000` on 35B `Looped-Qwen4-35B-A3B-FP8` (`12/12` bit-exact, `1.82x` over unpatched 3-pass AR, `1.18x` faster than 1-pass, `8.2%` exactness tax), paired with unified batch-invariant Metal 4 reasoning rebase ("Git-Rebase") on Apple M5 Max (`48/48` greedy exact, `3.20x`/`3.32x` unified and `1.98x` vs. mixed on unchanged active context, geometric maximal-coupling reuse law to `1.09 pp` MAE). |
| [`active-virtual-kv-os-v3/`](active-virtual-kv-os-v3/) | [Shrinking Neural RAM Without Breaking How the Model Reads It](https://nulldivide.com/research/active-virtual-kv-os-v3) | Exhaustive $2^8 = 256$ Global-NoPE Shapley circuit map on 4-bit Inkling-2-Mini (Apple M5 Max), `3:1` GQA override interference bounds vs. `O(1)` page swaps (`0.000000` KL collateral), and the frozen circuit-guided `SpanMerge-AM` compression frontier (`v8` `10.35x` unpadded / `12.43x` paged `45/60`; `v8b` `6.29x` / `7.55x` `52/60`, `94/96` warm escalation, `128/128` D3 at `10.2x` lower 8K KL, `25/32` mounted IFEval, `0/32` contamination, `0.00e0` Metal 4 parity). |

## License

Apache 2.0. See [`LICENSE`](LICENSE).
