# dense_decoder_stack_decode — notes

**Approach.** Pure XLA, layer loop unrolled like the baseline; only the attention path changed. Nothing
was measured on a TPU (none here): the speedups below are estimates.

The baseline concatenates the new token onto each layer's K/V cache and uses einsums whose batch dims
are not leading in the cache layout, so each cache is rewritten before it is read: ~3x cache bytes of
HBM traffic. That model fits the published baseline times (b8 and ctx8192 deltas ≈ 6·cache bytes at
2.83 TB/s). My version reads caches in place as canonical matmul operands
(`[B,C,512] @ block-diagonal Q [B,512,32]`, `P [B,32,C] @ V [B,C,512]`, keep the matching KV-head
block) and folds the new token's score/value into the softmax separately. Rounding points unchanged.
Weight matmuls are identical to the baseline (no Pallas: untestable here, and one regression loses
the rung).

**Checked (CPU).** Harness small workloads pass; `lower_check` clean on all five; scan clean; timed
shapes pass against the reference (2 input sets each), errors similar to the baseline's.

**Expected, if the traffic model holds.** b1/2048 ≈ 1.04x, b8 ≈ 1.2–1.3x, b1/8192 ≈ 1.1–1.15x.
Risk: if XLA still copies for the reshape, gains vanish (≈1.0x); the block-diagonal form costs 8x
attention MACs, expected negligible.
