## Approach

Implemented three Pallas TPU projection calls (Q, K, V), each with float32 MXU accumulation in VMEM and the required bf16 output rounding. Q/K fuse per-head RMSNorm and split-half RoPE into the final reduction step, avoiding materialization and rereading of their projection intermediates. V stores the rounded projection directly. RoPE computes only 64 cos/sin values per token, rounds them to bf16, then duplicates them.

Timed shapes use 1280-wide K tiles (two reduction steps) and 1024-wide output tiles. Prefill uses 512-token blocks; decode uses 64. These choices reduce weight, activation, and RoPE-table traffic. Estimated scoped VMEM remains below 32 MiB, including double-buffered inputs and epilogue temporaries.

## Validation

- `scan_solution.py`: passed.
- CPU harness, odd-token workload (all four input sets): `error: null`.
- TPU v7x lowering: all three workloads returned `null` errors.
- Timed TPU execution was unavailable in this sandbox.

## Expected speed

Prefill: approximately **1.15–1.35×** (0.69–0.81 ms), from fused Q/K epilogues and reduced memory traffic around the same MXU work.

Decode: approximately **1.05–1.20×** (0.017–0.019 ms), primarily from eliminating separate Q/K norm/RoPE kernels and intermediate traffic; the remaining time is dominated by streaming 31.5 MB of weights.
