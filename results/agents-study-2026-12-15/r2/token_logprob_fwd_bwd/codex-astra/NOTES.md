The Pallas kernel keeps eight complete FP32 rows in VMEM. It finds row maxima, sums shifted exponentials in 2,048-column strips, then scales the exponentials in place in the gradient buffer. Prefetched token IDs select one 8×128 tile per target for both the logit lookup and gradient correction. Double-buffered blocks occupy at most 30.33 MiB. Only the odd-width cases need padding.

The scanner passed and all five shapes lowered for TPU v7x. Both small workloads passed CPU TPU-interpret checks with two seeds. Additional checks covered uniform rows, dominant targets, tile boundaries and repeated final-column IDs.

Estimated speedups over the supplied baseline follow.

| Workload | Speedup |
|---|---:|
| qwen3_m64 | 1.45× |
| qwen3_m256 | 1.60× |
| qwen35_relaxed_m64 | 1.40× |

One logits read and one gradient write take roughly 28, 111 and 45 µs respectively at 2.8 TB/s. I assumed 60–65% of copy bandwidth after vector work and pipeline overhead. The 256-row case amortizes startup over 32 blocks. No TPU was available to verify native compilation or timings.
