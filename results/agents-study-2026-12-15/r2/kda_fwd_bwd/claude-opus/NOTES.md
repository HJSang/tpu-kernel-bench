# kda_fwd_bwd solution

**Approach.** Pure JAX/XLA chunked delta rule (WY form), chunk C=64 (T padded with segment-0 tokens), all 16 (head, batch) sequences batched together. The VJP comes from `jax.vjp` of my forward.
- Inside a chunk, the decay `exp(G_i - G_j)` is computed exactly per channel, with masking before `exp`, so nothing can overflow even at -5 log decay per token. That product has a hand-written custom VJP: two fused reductions, with `dG = a*da - b*db`.
- `(I + Akk)^-1` is built by recursive 2×2 block inversion (6 levels of batched matmuls), not `triangular_solve`, which runs as a sequential loop on TPU.
- Segments are handled in general: each token decays and updates only its own state slot, intra-chunk pairs are masked to the same segment, and state reads and writes are selected per slot.
- The state scan is unrolled over 4 chunks. All matmuls use f32 HIGHEST precision.

**Checked (CPU).** All 3 workloads pass the harness, and `lower_check` and `scan_solution` are clean. The worst error/limit is about 0.02, which is bf16 output rounding. It stays correct under stress: decay ≈ 0 with repeated keys and beta = 0.99, decay ≈ -5 per token, and random interleaved segment ids.

**Expected speed (public_training_smoke).** The baseline takes 2.99 ms. My program is a few dozen fusions plus about 6×16.7M-element exp/multiply/reduce passes, which I estimate at roughly 0.15–0.4 ms. That would be 5–15× faster. I have not measured it on a TPU.
