## Approach

A single Pallas TPU kernel processes 128-row batch tiles (64 for the 192-row smoke case). It retains each tile’s full FP32 logits in VMEM, computes a stable sum-reduced loss, reuses the exponentials for `softmax - one_hot`, and performs both analytic gradient matmuls. BF16 matmul inputs explicitly request FP32 accumulation/results. The full `[H,V]` FP32 `dw` accumulator stays in scoped VMEM; the first batch tile initializes it directly, avoiding a clear and first accumulation. Vocabulary tiles are 512 columns, and the final BF16 conversion is tiled to limit temporary storage.

This avoids materializing logits/probabilities in HBM and, unlike the shipped forward/custom-VJP path, does not recompute `x @ w` in backward. The medium kernel’s estimated storage is roughly 50–58 MiB and requests a 60 MiB VMEM limit.

## Checks

- Scanner: passed.
- CPU correctness: all three small workloads passed; `tokamax_small` passed all four input sets.
- TPU v7x lowering: every workload returned `null` errors.
- No device timing was available.

## Expected speedup

- `tokamax_small`: approximately **1.3–1.8×**, since the baseline’s large logit/probability traffic is significant at this short shape.
- `public_medium_smoke`: approximately **1.05–1.20×**, with matmul work dominant but HBM traffic and one projection recomputation avoided relative to materialized/shipped alternatives.
