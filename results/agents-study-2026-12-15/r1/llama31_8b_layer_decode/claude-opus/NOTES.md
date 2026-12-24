# llama31_8b_layer_decode

**Approach.** The projections and MLP use the baseline's XLA code unchanged (XLA's weight-streaming GEMVs are already near the HBM limit). Attention is replaced by one Pallas flash-decoding kernel:
- `seq_lens` is scalar-prefetched. The caches are reshaped (free) to `[B, cap, 1024]` and stay in HBM.
- One kernel invocation loops over every (request, chunk) pair, with multi-buffered manual DMA (3 or 4 slots, prefetching across requests). It fetches only `ceil(L/tk)` chunks per request: no poisoned tail, no per-request grid-step overhead.
- Scores use a block-diagonal Q `[32, 1024]` so that one MXU matmul covers all 8 KV heads. Softmax is online in f32, with the new token folded in at init.

**Checked.** The CPU harness passes on the correctness workload. A standalone interpret-mode test covers B=8/40 with lengths 0, 1, 511, 512, 513, full and others (max error ~0.01). `lower_check` gives null errors for all workloads, and the scan is clean.

**Expected speedup** (bytes: 432 MB weights + valid KV):
- b1: ~1.05x. 33 MB of KV read instead of 67 MB.
- b8: ~2x. 152 MB instead of 268 MB.
- b64: ~3x. 545 MB instead of 1.07 GB, and the baseline's attention looks compute-bound.
