# Approach

The solution uses the pinned Tokamax SparseCore destination-major kernel, with the CPU-only correctness fallback required by the harness. It keeps FP32 accumulation, stable route order, duplicate contributions, masking, odd-row/token padding, and the shipped VMEM partitioning.

Two optimizations were added:

- Route compaction uses exclusive prefix sums and one packed scatter for metadata and weight bits, replacing stable sorting plus four gathers. Invalid routes are discarded by out-of-bounds scatter.
- In the generic SparseCore path, adjacent compacted routes with the same destination are weighted, added in FP32, and scatter-added once. Pair/no-pair control flow is outside the column loop. The fixed two-route path is unchanged.

# Checks

- Both CPU correctness-only workloads pass.
- TPU v7x lowering succeeds for every workload.
- The solution scanner passes.
- New route metadata, weights, and counts were checked bit-for-bit against the shipped preprocessing over route counts 2/4/8/10 and all-valid, mixed, random, and uneven-pair masks.

# Expected speedup

- `public_two_route_8192`: approximately 1.1–1.25x, primarily from cheaper preprocessing.
- `public_generic_7168`: approximately 1.2–1.4x, from preprocessing plus 25% fewer scatter-adds for its validity pattern.
- `qwen3_5_397b_tp8_prefill_8192`: approximately 1.15–1.4x, from preprocessing and roughly 25–40% fewer scatter-adds, depending on random route alignment.
