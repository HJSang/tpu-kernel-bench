# llama31_8b_layer_decode — notes

**Approach.** Weight matmuls, RMSNorm, RoPE and MLP are the baseline's XLA ops unchanged (they already
run at HBM bandwidth). Only attention changes, for batch > 1: two Pallas kernels stream `k_cache` then
`v_cache` once each, in place (no concat copies), in 1024-slot blocks. `seq_lens` is a scalar prefetch;
the block index is frozen past the valid prefix, so masked slots are not fetched or multiplied. Softmax
(f32, bf16 rounding points per contract) and the new token's score/value run in XLA between the kernels.
KV heads are processed in quads with block-diagonal queries so every matmul is (16,128)-aligned.
Batch 1 and capacity not a multiple of 1024 use the baseline path verbatim.

**Checked (CPU only).** Harness correctness check passes; `lower_check` clean on all workloads;
`scan_solution` clean. A forced multi-block ragged test (capacity 512, 128-slot blocks,
seq_lens 0/1/127/128/129/300/385/512) matches the reference (worst error 0.51x tolerance).
The timed b8/b64 Pallas path itself only ran in interpret mode at small shapes.

**Not verified.** Nothing ran on a TPU. `lower_check` does not run Mosaic's layout passes, so the TPU
compile of the kernels and all timings are unconfirmed.

**Expected (estimates, not measured).** b1: 1.0x (same program). b8: ~1.5–2x. b64: ~2–3x — baseline
attention costs ~1.2 ms/GB of cache; this reads ~60% of the cache once.
