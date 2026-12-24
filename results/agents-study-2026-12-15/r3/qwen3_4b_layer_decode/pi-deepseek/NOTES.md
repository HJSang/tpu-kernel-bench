# qwen3_4b_layer_decode — approach

**Main idea.** `baseline.py` does `concat(k_cache, k_new)` / `concat(v_cache, v_new)`, which copies the
whole `capacity`-slot cache per request (≈0.27 GB for b8/8192, ≈1.07 GB for b64/4096, i.e. read+write+
re-read of the caches = 3x the unavoidable cache traffic; that alone explains the baseline's 0.368 /
1.345 ms at 2.8 TB/s). My `run` never materialises the grown cache: the score matrix is built directly
on the cache with a `pos < seq_len` mask, and the new token is one extra row of the softmax
(its contribution is added to the value matmul in float32). Traffic is then exactly
"weights (202 MB) + each cache read once".

**Score-matmul orientation.** I compute `K @ qᵀ` (`bckd,bkgd->bkcg`) so the contraction dim is already
the minor dim of the cache: the only transposes are of `q` (64 KB) and of the f32 score block (a
fusion layout choice) — no HBM round trip for the 134/537 MB caches.

Precision follows the contract: f32 RMSNorm stats, bf16 normed values/cos/sin, bf16 RoPE,
bf16-rounded scores times `128**-0.5`, f32 softmax → bf16 p, f32 matmul accumulation, bf16 residual.

**Checked (CPU):** harness correctness on `odd_empty_and_full_cache` (error null) and, via the same
`harness.check`, on both timed workloads (2 seeds each) — hidden/k/v worst error is 0.58x the
tolerance, 0 elements outside. `scan_solution.py` clean; `lower_check` lowers all three workloads
for TPU7x with no errors.

**Expected speed (bandwidth model, 1.13x overhead as measured on the baseline):**
b8/8192: 0.47 GB → ≈190 µs vs 368 µs (≈1.9x). b64/4096: 1.27 GB → ≈510 µs vs 1345 µs (≈2.6x).
