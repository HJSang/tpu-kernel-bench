# flash_attention_bwd — notes

**Approach (pure JAX/XLA, no Pallas), chosen from static shapes:**

- `seq <= 2048` (b4_s1024, b1_s2048, small workloads): the baseline program unchanged. Its time matches
  an HBM-traffic model (~13.5 passes over the seq² array at ~5.6 TB/s read+write); I could not verify
  a win without a TPU, so I kept the baseline path.
- `seq > 2048` (b1_s4096): hand-written analytic VJP over row chunks of 1024 queries. Chunk r only uses
  keys `0..end(r)`, so 62.5% of the square is computed, seq² intermediates are ≤16 MiB/head (like the
  s2048 case, where the baseline is 2.2x more efficient per element than at s4096), and MXU operands
  (P, dS) are explicit bf16. dk/dv partials are summed in float32 per key block, then cast once.

**Checked (CPU only):** harness correctness on all five workloads; chunked path forced at several
seq/chunk sizes vs the float64 reference (0 elements outside tolerance, worst error ≈0.6x the limit,
same as baseline); `lower_check` all null; `scan_solution` clean. Nothing was timed on a TPU.

**Expected speedup (unmeasured estimates):**

- b4_s1024, b1_s2048: 1.0x (identical program).
- b1_s4096: ~2–4x (2.74 ms → roughly 0.7–1.3 ms): 0.625x work from causal skipping, times up to
  2.2x if chunks run at the per-element rate seen at s1024/s2048.
