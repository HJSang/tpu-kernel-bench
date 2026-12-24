# llama31_8b_layer_decode — notes

**Approach (plain JAX/XLA, no Pallas).** Fitting the baseline's TPU times to bytes touched gives
≈0.14 ms for the 433 MB of weights plus ≈3.5 passes over the KV caches, so the attention's cache
handling is the avoidable cost. For batch > 1, `solution.py` drops the two
`concatenate([cache, new_token])` copies: cache scores and the new token's score are computed
separately and joined in a manual float32 softmax; the new token's `p*v` is added to the float32
accumulator before the bf16 rounding. Rounding points are unchanged. Batch 1 keeps the baseline graph
verbatim (weight streaming dominates; nothing safe to win).

**Checked (CPU only, nothing timed on a TPU).** Harness correctness check on the small workload
passes; `lower_check` is clean for all four shapes; `scan_solution` is clean. Worst error/limit matches
the baseline (0.51 vs 0.51 on hidden) on both code paths.

**Expected, unmeasured.**
- b1: ~1.00x (same program as baseline).
- b8: up to ~1.7x, b64: up to ~2.4x, if XLA materialises the concats and reads the caches in place
  for the einsums. If XLA still needs a layout copy of the caches for the batched dot, the gain
  shrinks toward ~1.0x; it should not be slower, since the graph is the baseline's minus the concats.

Not attempted: a Pallas kernel skipping masked cache blocks (bigger upside, but unverifiable here).
