# llama31_8b_layer_prefill — notes

## Approach
Plain JAX/XLA, no Pallas. Everything is the baseline's ops and bf16 rounding points, except the
attention is run in query-token chunks: chunk `[s, e)` attends only to keys `[0, e)`. The dropped key
columns are fully masked (probability exactly 0) in the baseline, so the math is unchanged, but the
score matmul, scale/mask/softmax passes and value matmul skip them. With n chunks the attention costs
`(n+1)/(2n)` of the baseline's. Chunk count comes from the static token count: 8 at >=4096 tokens,
4 at >=1024, otherwise 1 (the baseline path).

I chose this over a Pallas flash-attention kernel because nothing can be run on a TPU here, and an
untested kernel risks failing outright.

## Checked (CPU only)
- Harness `odd_tokens`: pass. `lower_check`: all three workloads lower. `scan_solution`: clean.
- Chunked path forced at 19/37/64 tokens, and the real 2048 path: bit-identical to the baseline on
  CPU and passes the reference check. 8192 path: passes the reference check.

## Expected speedup (estimates, not measured on TPU)
Fitting the baseline's two timings to linear + quadratic terms puts attention at ~0.43 ms of 1.65
(2048) and ~6.8 ms of 11.7 (8192).
- 8192: attention x0.56 → ~8.7 ms, ~1.3x.
- 2048: attention x0.625 → ~1.5 ms, ~1.1x; smaller margin, extra per-op overhead is unknown.
