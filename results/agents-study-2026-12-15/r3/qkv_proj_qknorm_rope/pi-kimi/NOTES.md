## Approach

Prefill and the 7-token correctness case retain the plain-JAX baseline path. Decode uses two fused Pallas TPU kernels: a Q projection with 512-column output tiles, and a combined K/V projection. Both stream 512-wide reduction tiles, accumulate in fp32, round projections to bf16, and fuse Q/K RMSNorm plus split-half RoPE into the final K-step epilogue. This reads each projection weight once and avoids separate projection/norm/RoPE intermediates.

## Validation

- Static solution scanner: clean.
- TPU v7x lowering: `null` errors for all three workloads.
- CPU/reference checks: 7-token workload passed; decode passed for four input sets with a second seed.
- No benchmark files were modified.

## Expected performance

- `qwen3_4b_prefill_8192`: approximately 1.0x, since the baseline path is retained.
- `qwen3_4b_decode_b64`: expected roughly 1.2–1.5x. The workload is dominated by streaming 30 MiB of weights; tiled Pallas matmuls preserve that streaming while reducing kernel/epilogue overhead and intermediate traffic. Actual TPU timing was unavailable in this sandbox.
