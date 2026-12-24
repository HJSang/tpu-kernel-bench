# qwen35_27b_gdn_layer_decode

**Approach (pure JAX/XLA, no Pallas).** The six weight-streaming linears (~765 MB of bf16 weights) are
already HBM-bandwidth bound at batch 8, so they are kept exactly as the baseline. The changes:

1. **Recurrent state step.** The baseline touches the 128x128 f32 states in four operations: decay pass,
   `k@S` matmul, rank-1 update pass, `q@S'` matmul. Using `q@S' = e^g (q@S) + (q.k) delta`, the solution
   does one stacked `[k;q] @ S` batched matmul (same `dot_general`, HIGHEST precision) and one fused
   pass `S' = e^g S + outer(k, delta)`.
2. **Depthwise conv.** The baseline `einsum("btc,ct->bc")` lowers to a 10240-way batched dot plus a
   transpose; replaced by a fused 4-term elementwise sum (bf16 products exact in f32).
3. Small elementwise steps computed in f32 with rounding at the reference's bf16 points.

**Checked (CPU only, no TPU available).** Harness `odd_batch` passes; scan and `lower_check` clean for
all three shapes. On batch 3 and 8 the errors are below the baseline's (hidden_out 0.57x of limit vs
0.75x; rec_state 0.27x vs 0.50x).

**Expected, not measured.** b64: about 1.3-1.5x (state is 201 MB; roughly half its traffic removed).
b8: about 1.05-1.1x (state only 25 MB, linears dominate). A single-pass Pallas state kernel could gain
more but could not be compiled for the TPU here, so I did not risk it.
