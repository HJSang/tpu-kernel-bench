# linear_softmax_cross_entropy_fwd_bwd — notes

**Approach (pure XLA, no Pallas).** Baseline timings scale with B·V, not B·H·V, so
the cost is passes over the [B,V] tensor, not the MXU. `solution.py` keeps the
materialized float32 logits but writes the VJP by hand:

- no one-hot scatter (fused iota compare), no reduction over the cotangent,
- no full log-prob tensor just to gather B values (gather from logits),
- `g = softmax - onehot` emitted directly in bf16 (half the bytes, read by both
  backward matmuls),
- all three matmuls take bf16 operands with float32 accumulation
  (`preferred_element_type`): no f32 copies of x/w, no result transpose for dw.

Loss, logits, exp and sums stay float32.

**Checked (CPU only; nothing was timed on a TPU).**
- Harness correctness: all 5 workloads `error: null`; `lower_check` and
  `scan_solution` clean.
- Saturated case over 240 input sets: at most 10 dw elements outside
  tolerance (13 allowed, mean 2.8), worst error 2.3× the limit (10× allowed).
  This is the tightest margin; it comes from bf16 rounding of `g`.

**Expected speedup (estimate, unmeasured).** By my count the baseline moves
roughly 900 MB through HBM on the medium shape versus roughly 480 MB here, with
the same single exp pass and three matmuls. I expect about 1.2–1.5× on both
`tokamax_small` and `public_medium_smoke`. A fused Pallas kernel could go
further but could not be validated without a device.
