## Approach

One fused Pallas kernel per shape. For `T=1`, a batched `[E,E]` rank comparison and two-stage sublane reduction replace the shipped 7x7 tiled rank loop. Selecting `>=` versus `>` by expert index preserves exact lowest-ID tie breaking; rank-to-slot gathering is unchanged. Multi-token workloads retain the shipped iterative argmax/mask path, with a redundant mask removed from already-shifted positive BF16 score bits. Normalization and routed scaling use reciprocal-plus-multiply. FP32 sigmoid, BF16 score rounding, unbiased weights, epsilon, and scale are preserved.

## Checks

- Solution scanner: passed.
- CPU harness, all three untimed workloads: all errors `null`.
- TPU v7x abstract lowering, all six workloads: all errors `null`.
- Four seeded margin inputs each for timed `T=1` and `T=16`: passed.
- Random and exact-tie inputs for `(T,E)=(1,896),(2,896),(3,288)`: exact IDs and zero observed weight error.
- Rank uses a 64 MiB VMEM limit; iterative kernels retain 4 MiB. No TPU timing was available.

## Expected speed

`T=1`: roughly 1.1–1.4x by batching 49 tile iterations into one comparison/reduction pipeline. `T=16` and `T=64`: parity to a small gain (about 1.00–1.05x) from fewer vector operations while retaining the proven selection path.
