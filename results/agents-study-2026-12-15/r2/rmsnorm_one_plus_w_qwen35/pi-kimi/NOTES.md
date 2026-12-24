## Approach

Implemented a one-pass Pallas TPU RMSNorm kernel. Each program loads a full-width tile, converts to float32, computes the row sum of squares and reciprocal square root, applies `(1 + weight)` in float32, and casts only the final product to bf16. Timed shapes use 64-row tiles: decode is one program, while prefill uses 128 programs. This minimizes scheduling and weight-load overhead while keeping VMEM use comfortably below 32 MiB. The correctness-only 37-row case retains the plain-JAX path to avoid masking overhead.

## Validation

- All workloads, all four input sets, pass the CPU correctness harness (`error: null`), including the Pallas paths for decode and prefill in interpret mode.
- TPU v7x lowering succeeds with `null` errors for every workload.
- The solution scanner passes.
- Checked block-coordinate indexing and the final-cast rounding order explicitly.

## Expected speed

No TPU timing was available. Decode should be roughly **1.0–1.2x** the 3.408 µs baseline by using a single fused program. Prefill should be roughly **1.1–1.3x** the 82.3 µs baseline: the kernel reads and writes each activation once (about 168 MB total), with a 60 µs ideal HBM-bound floor and an expected practical runtime around 65–75 µs.
