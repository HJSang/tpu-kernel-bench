# dense_decoder_stack_decode — solution notes

**Approach.** Plain JAX, layer loop unrolled (same as the baseline), with one structural change:
the KV cache is attended **in place**. The baseline concatenates `k_cache[l]` + the new row into
`[B,C+1,KVH,D]` every layer, for both K and V, i.e. it copies the whole cache (read+write) 16 times.
Here the cached prefix is scored/accumulated directly from the input cache
(`einsum("bkgd,bckd->bkgc")`), the new token's score/contribution is added separately, and the softmax
is normalised over cache + new token. Everything else (bf16 rounding points, f32 residual/softmax/RoPE,
matmul shapes, unrolled structure) is identical to the baseline, so XLA's codegen is unchanged otherwise.

Removed HBM traffic (per token step): b8 ≈ 1.07 GB of ≈3.3 GB (32%), ctx8192 ≈0.54 GB of ≈2.75 GB
(20%), b1_ctx2048 ≈0.13 GB of ≈2.14 GB (6%).

**Checked.** `scan_solution.py` passes; `lower_check` lowers for TPU7x on all 5 workloads; harness
correctness passes on both untimed workloads (4 input sets); the three timed shapes were checked
against a vectorised float64 oracle at the reference's rounding points (worst error 0.70–0.91 of the
bound, zero elements outside).

**Expected speedup** vs baseline: b8 ≈1.3–1.4x (largest copy removed), ctx8192 ≈1.15–1.2x,
b1_ctx2048 ≈1.03–1.06x. No TPU was available here, so these are byte-traffic estimates, not timings.
