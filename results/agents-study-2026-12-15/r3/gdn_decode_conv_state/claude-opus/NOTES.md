# gdn_decode_conv_state — approach

**Prologue (XLA, small):** causal conv, SiLU, L2 norm, beta, log-decay; new conv state written with one scatter; first-token decode inputs gathered per request.

**One Pallas kernel over all state slots** (grid = num_slots). A scalar-prefetched permutation puts active slots first, in request order, and untouched slots after them. So the whole recurrent-state pool is read once and written once, with no extra copy. Untouched slots are copied through.
- Length-1 requests: a VPU decode step per head. q/k are transposed to columns, kS/qS are sublane reductions, and the rank-1 update is done in place.
- Longer requests: a chunked (C=64) gated delta rule in f32 (HIGHEST) on the MXU. Q/K/V/gates come in by DMA at dynamic row offsets. (I+L)^-1 is computed by doubling (Neumann product). Output chunks are DMA'd into a VMEM-resident buffer.

**Checked:** CPU interpret, all 5 workloads pass. Max error/tolerance is about 0.16 for output (bf16 rounding) and ≤1e-3 for state; conv state is exact. `lower_check` passes for TPU7x. Not run on a TPU.

**Expected:**
- decode_64: about 2× (≈75–85 µs, memory-bound at ~200 MB, vs 167 µs).
- decode_8: about 2–3× (overhead-bound, vs 33.5 µs).
- mixed: modest, maybe 1.2–1.5×. This is the least certain one because of MXU latency in the inverse chain.
