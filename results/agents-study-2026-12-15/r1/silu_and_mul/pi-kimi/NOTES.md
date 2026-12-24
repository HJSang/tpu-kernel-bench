## Approach

The two prefill shapes retain the baseline’s exact fused JAX expression: they already run at approximately HBM copy bandwidth, so changing their kernel risks a regression without a meaningful bandwidth opportunity.

The 64-row decode shape uses one fused Pallas kernel with 8-row, full-width panels. Gate and up are loaded directly as two views of the packed input, with no split/copy. SiLU is evaluated as `x/2 + |x|*tanh(|x|/2)/2`, using a degree-5/4 Pade approximant and saturation beyond `|x|=8`. This removes the exponential while preserving the required intermediate bf16 rounding. VMEM use is only a few MiB, below the raised 64 MiB limit.

## Checks and expected speed

- Solution scanner: passed.
- TPU v7x lowering: all five workloads returned `null` errors.
- CPU harness correctness-only workloads: passed.
- Full 256-row real fixture and four random decode input sets: passed.

Expected speed versus baseline: **1.00x** for both prefill workloads (same code), and approximately **1.1–1.3x** for decode from eliminating transcendental evaluation; actual TPU timing was unavailable.
