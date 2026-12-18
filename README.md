# inkling-lab

Shared lab repository of reproducible Rust/Metal 4 runners, Python verifiers, figure generators, and verified raw JSON run receipts accompanying Inkling-2-Mini memory and systems research notes on [nulldivide.com/research](https://nulldivide.com/research).

## Experiments

| Directory | Write-Up | Summary |
| :--- | :--- | :--- |
| [`mutable-zrk-ram-and-multiplex/`](mutable-zrk-ram-and-multiplex/) | [Mounting Pre-Compiled Memory Into NoPE Attention](https://nulldivide.com/research/mutable-zrk-ram-and-multiplex) | 4,700+ local Apple M5 Max traces on 4-bit Inkling-2-Mini mapping the real break-even point of quantized Global-NoPE KV pages (`.zrk3`), isolating post-answer EOS echoing and single-semicolon carving cliffs, testing mounted-page IFEval and forced-mount contamination, and contrasting plain page-table swapping against in-place cache surgery, 3-world superposition, and prefetching. |

## License

Apache 2.0. See [`LICENSE`](LICENSE).
