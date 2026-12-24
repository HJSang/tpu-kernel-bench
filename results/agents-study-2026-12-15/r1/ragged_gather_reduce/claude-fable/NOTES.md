# ragged_gather_reduce — notes

## Approach
`/work/solution.py` is plain JAX/XLA: one row gather per route (dense
`[tokens, hidden]` BF16, same layout as `x`), then a single fused elementwise
widen → weight → mask-select → FP32 sum over routes → BF16 cast. No
`[tokens, routes, hidden]` FP32 intermediate, no middle-axis reduce. No Pallas.

## Checked (CPU only; nothing was run or timed on a TPU)
- Harness correctness on both untimed workloads: `error: null`.
- Against the float64 reference at the `public_two_route_8192` and
  `public_generic_7168` shapes (one seed): passes, max abs error 0.0156.
  The qwen shape was not run on the CPU.
- `lower_check`: all five workloads lower for TPU7x. `scan_solution`: clean.

## Expected speed — honest
I do **not** expect this to beat the shipped SparseCore kernel. It is the
same family as `baseline.py`, which is already slower than shipped on all
three timed workloads. Expect R1 only; likely slower than shipped on
`public_two_route_8192`, `public_generic_7168` and the qwen workload.

## Not attempted
A SparseCore kernel (indirect-DMA gather, optionally with a TensorCore
reduce) is the only route I see to matching shipped. I did not ship one: SC
kernels cannot be compiled or verified here, and a device compile failure
would forfeit correctness.
