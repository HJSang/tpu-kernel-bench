# Approach

The batch-8 Llama workload uses one Pallas TPU megakernel for the entire 16-layer stack. Each projection is tiled into 512x512 weight blocks with bf16 MXU dots and float32 accumulation; activations and residuals remain on chip between all operations, including across layer boundaries. Attention computes cached and new-token contributions separately, avoiding large concatenated K/V temporaries while preserving the exact visibility mask and required bf16 rounding points. The kernel requests the full 64 MiB VMEM limit.

The two batch-1 timed workloads retain the unrolled XLA baseline path, avoiding regressions where its measured bandwidth is already higher. Dispatch is based only on static shapes.

# Checks

- CPU harness: `tiny` and `boundary` both pass.
- An additional 16-layer, batch-8 reduced-width interpret-mode test passes against the NumPy reference.
- TPU v7x lowering succeeds with `null` errors for every workload.
- The solution scanner passes.

# Expected speed

- `llama1b_b8_ctx2048`: approximately **1.1–1.4x**, from continuous large-block weight streaming and elimination of inter-layer/operator drains; no device measurement was available.
- Both batch-1 workloads: **1.0x** (same baseline implementation).
