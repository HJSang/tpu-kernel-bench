# Approach

The solution keeps the upstream MegaBlocks Pallas grouped-matmul algorithm, including its handling of empty groups, partial K/N tiles, and output tiles shared by multiple groups. It changes only the static tiling from `(128, 128, 128)` to `(128, 256, 256)`. This quarters the number of Pallas program instances for every timed shape while preserving exactly the same padded M work at group boundaries. Keeping `tm=128` is important because the supplied nonuniform group offsets make larger M tiles perform substantial unnecessary matmul work. Double-buffered tiles and the float32 accumulator use far less than 32 MiB of VMEM.

# Checks

- CPU correctness passed for all three correctness-only workloads, including empty groups and irregular `k=192, n=160`.
- TPU7x lowering succeeded with no errors for every workload.
- The solution scanner passed.

# Expected performance

I expect roughly **1.2–1.8×** on each of the four timed workloads. They all benefit from 4× fewer K/N program instances and larger MXU operations; `m1024_k512_n1024_g8` and `m2048_k1024_n512_g16` have the most baseline program overhead and may benefit most. Actual speedup depends on Mosaic’s pipelining of the larger dots, so these are estimates rather than TPU measurements.
