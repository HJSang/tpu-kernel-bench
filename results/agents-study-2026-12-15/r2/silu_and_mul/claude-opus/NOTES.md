# silu_and_mul

**Approach.** I pick the path from the shapes:
- **Prefill (8192x19456, 4096x28672):** keep XLA's fused elementwise kernel, the same code as the baseline. Qwen prefill moves 478 MB in 0.172 ms, which is already the ~2.8 TB/s copy roofline. Llama is at about 95% of it. A Pallas streaming kernel would not reliably beat these by 2% and could easily lose, so I did not use one.
- **Decode / small tokens (64x19456):** a Pallas kernel. It reads the gate and up column blocks straight out of the packed array through two BlockSpecs (no split copy). It uses 4 grid steps of 64x2432 blocks, so DMA overlaps compute and per-step overhead stays small. The math is f32 SiLU, rounded to bf16, then multiplied in f32 and rounded to bf16, which is exact against the contract.

**Checked.** The CPU interpret-mode correctness check passes (odd_tokens and the real Qwen layer-18 fixture, which goes through the Pallas path). The TPU v7x lowering check shows no errors on any workload, and the solution scan passes. Nothing was run or timed on a TPU.

**Expected speed.** Prefill about 1.00x (same program as the baseline). Decode: the baseline takes 3.48 us for 3.7 MB (about 1 TB/s), and the roofline is about 1.3 us. I expect roughly 2–2.5 us, about 1.4–1.7x faster, but this is untested.
