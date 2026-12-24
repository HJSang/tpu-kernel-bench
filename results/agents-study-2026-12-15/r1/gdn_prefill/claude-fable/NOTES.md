# gdn_prefill notes

**Approach.** Pure JAX/XLA, float32 throughout (every matmul `precision=HIGHEST`), chunk-64 form of the
recurrence instead of a per-token scan. Per chunk and value head the deltas solve `(I+L)Δ = βV − βγK·S0`.

- One Gram matmul `[Q;K]Kᵀ` per chunk and key head.
- `(I+L)⁻¹` for all chunks at once by block doubling (block forward substitution, so stable). Blocks
  of 16 or less use broadcast-multiply-reduce; the 32-block level uses dot_general.
- Two batched matmuls precompute an affine map per chunk: `[S_end; O] = lin·S0 + bias`.
- Sequential part: one `[192,128]×[128,128]` matmul per chunk and head, unrolled (64 or 16 steps).

**Checked (CPU only).** Harness `odd_tokens` passes; `lower_check` and `scan_solution` are clean.
Against `reference.py`: both timed shapes, padded multi-chunk T, the `lax.scan` fallback, and
adversarial inputs (g≈0, correlated keys, β=0.97). Worst error 0.15 of tolerance on `out` (bf16
output rounding), under 0.001 on state.

**Expected speed: not measured, no TPU here.** About 23 G MACs of MXU work plus about 3 GB of HBM
traffic; I estimate 3–6 ms on both workloads, roughly 8–15x on b1_4096 and 5–10x on b4_1024. Main
risk: the unknown cost of HIGHEST float32 batched dot_general on v7x.
