Decode keeps the baseline’s unrolled expert loop. I expect about 1.0× speed because the TPU StableHLO operations match and the 1.59 GB of weights already take about 0.57 ms to stream at 2.8 TB/s.

Prefill sorts the four routes per token into expert order, groups the routes by expert, and runs both projections in 512-row blocks. Each expert gets enough blocks for all of its tokens. The inverse permutation skips padding and restores ascending expert order for bf16 addition.

I expect roughly 2–3× speedup on prefill. The loop executes at most 63 blocks versus 256 equivalent blocks in the baseline. Smaller matmuls, repeated weight reads, sorting and gathers reduce the arithmetic savings.

The solution passed the static scanner, TPU v7x lowering for all three shapes, and the four-input CPU odd-token check. I also compared reduced-width, 4,096-token cases with the reference, including empty experts and all tokens choosing the same four experts. TPU timings and full-width timed-workload correctness remain unverified.
