## Approach

- Decode (`b1` and `b64`) and the irregular correctness workload use the original plain-JAX matmul path; decode is already HBM/weight-streaming bound.
- Both prefill workloads use a Pallas TPU kernel that computes the gate and up projections together, keeps both float32 accumulators in VMEM, applies SiLU and multiplication in the kernel, and writes only one bf16 intermediate. The down projection remains XLA’s tuned bf16 matmul with float32 accumulation.
- The 1024×512 output tiles and 256-wide reduction tiles provide weight/activation reuse while keeping scoped storage below the raised 64 MiB VMEM limit. No runtime autotuning or caching is used.

## Checks

- `scan_solution.py`: passed.
- `tkb.lower_check`: all five workloads lowered for TPU7x with no errors.
- Provided CPU untimed correctness check: passed.
- Direct fused-kernel numerical test at its final tile configuration: no elements outside tolerance (maximum absolute error 0.015625).

## Expected performance

- `llama31_8b_decode_b1`, `llama31_8b_decode_b64`: approximately 1.0× (same baseline path).
- `llama31_8b_prefill_4096`: expected roughly 1.05–1.10× by eliminating materialization and rereading of separate gate/up tensors.
- `qwen3_4b_prefill_8192`: expected roughly 1.03–1.08× from the same traffic reduction; XLA retains the tuned down matmul.
