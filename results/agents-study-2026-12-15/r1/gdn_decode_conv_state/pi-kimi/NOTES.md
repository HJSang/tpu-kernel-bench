# Approach

Specialized Pallas kernels replace the general Tokamax wrapper. Decode uses asynchronous HBM gathers/scatters, FP32 convolution/SiLU, normalized packed heads, and one fused K/Q batched MXU projection. It batches eight requests for the 8-head layout and four for 24 heads; a no-write trailing program avoids a final-tile interpret-mode hazard. Aliased state tensors preserve inactive slots without full-tensor copies.

The mixed workload runs decode followed by four 128-token chunked-prefill tiles. Prefill implements the triangular delta-rule solve, cumulative scalar gates, and convolution/recurrent carries. Q·K is computed before head repetition, with TPU-friendly gate transposes. Tiny correctness-only cases use plain JAX.

# Checks and expected speed

- CPU harness, all five workloads and four input sets: all `error: null`.
- TPU v7x lowering, every workload: all errors `null`.
- Rule scan: clean.
- VMEM limit: 64 MiB; estimated working sets fit.

No TPU was available for measurements. Estimated speedups are **1.4–2x** for `decode_8_h2_v8` (one launch replaces decode plus empty-prefill launches), **1.05–1.25x** for `decode_64_h8_v24` (similar state traffic, less conversion and launch overhead), and **1.05–1.2x** for mixed (specialized decode and leaner chunked prefill). These are estimates, not measured results.
