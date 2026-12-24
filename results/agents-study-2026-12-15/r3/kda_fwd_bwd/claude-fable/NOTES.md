# kda_fwd_bwd notes

**Approach.** Pure JAX/XLA, no Pallas. Each (head, batch, state-slot) is a lane; tokens outside
the lane's slot are identity steps, so any segment layout works. Time is cut into 16-token
chunks. In a chunk the delta rule is solved in closed form (16x16 unit-triangular inverse via a
nilpotent Neumann product, decay ratios kept in float32 range by a mid-chunk reference). The
only sequential work is two unrolled chains over chunk boundaries (state forward, adjoint
backward), two small batched matmuls per step. The VJP is hand-derived: all gradients are
batched matmuls of chunk-boundary states; the gate gradient uses a telescoping identity
(reverse cumsum within a chunk, re-anchored at each boundary). All matmuls use
`precision="highest"`, so CPU numerics match the TPU.

**Checked (CPU only).** Harness passes all three workloads; errors are ≤2% of tolerance.
Also passes with random interleaved segment ids and saturated gates. `lower_check` and
`scan_solution` clean.

**Not measured:** any TPU timing. No TPU here.

**Expectation for `public_training_smoke` (baseline 2.99 ms).** About 90 small matmuls and
~200 fused ops, no C×C×K tensors and no autodiff tape; I guess 0.5–1 ms (3–6x). Main risk:
`highest`-precision float32 matmuls being slow on the MXU. Simulated bf16-input matmuls also
pass (worst error 30% of tolerance), so default precision is a fallback.
