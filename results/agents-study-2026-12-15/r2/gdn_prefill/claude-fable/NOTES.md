# gdn_prefill notes

**Approach.** Plain JAX/XLA. The per-token scan is replaced by HF's chunk-64 form, rearranged
so each chunk is one affine map of the chunk-start state: `[S_end; out] = P·S0 + Z`. `P`, `Z` are built
for all chunks at once from batched MXU matmuls (Gram matrices per key head, shared by its 3 value
heads; unit-triangular inverse by exact recursive block doubling, 10 matmuls). Only `P·S0 + Z` is
sequential: 64 (b1) or 16 (b4) scan steps of one matmul each. Tokens are zero-padded to a multiple of 64.

**Precision.** State, accumulation and elementwise math are float32. Matmul operands are bf16 hi + bf16
residual, folded into one product by tripling the contracted axis (hi·hi + hi·lo + lo·hi). Final-state
error ≈1e-5 abs (0.001× tolerance); `out` error is its bf16 rounding.

**Checked (CPU only).** Harness correctness on all workloads at full shapes (two seeds), padded shapes,
g = 0 / −60 edge cases, `lower_check`, `scan_solution`.

**Expected speed: not measured, no TPU here.** ~95 G bf16 MACs plus a few GB of HBM traffic per call on
either workload; estimate 3–8 ms versus 48.2 / 33.4 ms (5–10×). Main uncertainty: XLA's throughput on
3072 small batched matmuls.
