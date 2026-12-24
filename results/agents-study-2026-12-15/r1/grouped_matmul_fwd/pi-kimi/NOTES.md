# Approach

I kept the upstream MegaBlocks grouped-matmul kernel, including its dynamic group metadata, empty-group handling, partial-tile masks, and float32 accumulation, but shape-specialized its tiling. Timed workloads use `(tm, tk, tn) = (128, k, n)`, making each output tile a single-K-step, single-N-tile operation. Small/irregular correctness workloads retain `(128, 128, 128)`.

The default timed schedules require 16 K/N programs per active M-tile for the three `k=512, n=512/1024` cases and 32 for `k=1024, n=512`; the new schedules require one. This removes repeated accumulator initialization, output read/modify/write traffic, LHS reloads, and program overhead. Peak scoped storage remains only a few MiB, well below 32 MiB.

# Validation

- Static solution scanner: passed.
- CPU reference checks: all seven workloads passed, including all four timed shapes and empty/shared/irregular groups.
- TPU v7x lowering: all seven workloads returned `null` errors.
- No device timing or autotuning was performed.

# Expected speed

I expect roughly 2–5x on all four timed workloads, with the largest relative gains on `m1024_k512_n1024_g8` and `m2048_k1024_n512_g16` because they eliminate 32 inner programs per M-tile. Actual gains will be bounded by MXU and HBM time; no workload retains a slower path.
