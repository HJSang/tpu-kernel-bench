# mla_decode_absorbed — fused single-pass Pallas decode kernel

**Approach.** One Pallas TPU kernel does attention end to end; only the two
tiny weight projections stay in JAX. Per request (grid = batch,
`PrefetchScalarGridSpec` for `seq_lens`):

* queries are absorbed outside the kernel: `q_nope @ w_uk` (fp32 acc) with the
  YaRN scale folded in, making the softmax base-2 (`exp2`) — no extra
  per-element multiply;
* `c_kv`/`k_pe` tiles (512 positions) arrive via `make_async_copy` into
  double-buffered VMEM, so the cache is read from HBM once and the next tile
  overlaps the current matmuls;
* a `lax.while_loop` runs only over the *valid* blocks (`seq_lens[b]`), doing
  `q_abs@c_kvᵀ + q_pe@k_peᵀ` on the MXU, masking the tail columns with −1e30
  (poison never read), an unnormalised `exp2` softmax that feeds straight back
  into the running latent accumulator, then `acc/sum` written out as bf16.

`latent @ w_uv` closes the loop; no logits, probabilities or latent are ever
materialised in HBM.

**Checks.** scanner clean; `lower_check` all `null` (TPU7x); interpret-mode
correctness: `odd_batch_capacity` vs fp64 reference (worst err 0.92× tol), both
timed shapes vs fp32 baseline (0.26× / 0.36× tol, none outside).

**Expected speedup** (device clock, one HBM pass over the cache):
b8/c8192 ≈ 3.5× (0.15 → ~0.04 ms), b64/c4096 ≈ 2.3× (0.55 → ~0.24 ms).
