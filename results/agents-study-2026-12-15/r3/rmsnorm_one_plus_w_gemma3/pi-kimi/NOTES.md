## Approach

`run` uses a single fused Pallas TPU kernel for the two large timed shapes. Each program loads a row block and the full weight vector, converts to float32, computes the rowwise sum of squares and `rsqrt(mean + 1e-6)`, applies `1 + weight`, and stores bf16. Prefill uses 64 rows per program; q/k norm uses 1024 rows by 128 columns. These blocks reduce program-control overhead and provide large DMA transfers while keeping VMEM usage comfortably below 32 MiB. The tiny decode workload and irregular correctness workload retain the plain-JAX baseline path to avoid custom-kernel launch overhead and padding.

## Checks

- `scan_solution.py`: passed.
- CPU harness on `odd_rows`: passed with `error: null`.
- TPU v7x lowering: all four workloads returned `null` errors.
- Direct Pallas numerical tests at hidden sizes 5376 and 128 matched the float64 oracle to approximately one bf16 ULP.

## Expected timing

Decode should match the baseline (same path). Prefill should improve by roughly 1.1–1.3x through one-pass fusion and large pipelined transfers; its baseline is below measured copy bandwidth. Q/k norm should improve by roughly 1.3–2x because larger row blocks amortize reduction and program overhead. These are estimates; no TPU was available locally.
