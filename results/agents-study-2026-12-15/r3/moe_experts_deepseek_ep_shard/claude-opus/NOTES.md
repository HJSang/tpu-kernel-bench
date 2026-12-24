

**Approach.** Local routes are sorted by expert into a row buffer where each expert's group is padded to a multiple of the block size (16 rows for decode, 128 for prefill). Two Pallas kernels use scalar-prefetched block→expert maps: (1) gate/up matmuls with bf16 rounding plus SiLU·up, and (2) the down projection. The weight tile is the outer grid axis and the row block the inner axis, so each expert's weights are streamed from HBM once. Dead blocks are clamped. Contributions are gathered back per token, weighted, and accumulated in ascending expert order with per-step bf16 rounding. The shared expert is a dense XLA MLP.

**Checked.** Against reference.py on CPU in interpret mode at reduced D/F (T=5, 64 and 300 (both block sizes) plus a case with no local routes): 0 mismatches. lower_check gives null errors for all workloads and the scan passes. The full-size harness run was OOM-killed on this 15 GB host, so it was not run.

**Expected.** Decode b64: about 1 ms (bound by reading the hit experts' weights) against 7.0 ms, so about 6–7×. Prefill 4096: about 2–3 ms (weights read once plus ~0.7 TFLOP on the MXU) against 523 ms, so over 100×.
