## Approach

For the 64-token decode workload, a Pallas TPU kernel fuses MXFP4 nibble unpacking, exponent scaling, bf16 conversion, the float32-accumulating MXU matmul, and bias addition. Each program handles a 64×128 output tile and the complete K dimension. E2M1 values are constructed directly as bf16 bits rather than gathered from a table, and the packed weights are never materialized in HBM.

The two 4096-token prefill workloads retain the baseline XLA implementation, avoiding repeated weight dequantization across token tiles and preserving its strong large-matmul performance.

## Validation

- Provided CPU correctness check on `odd_tokens`: passed.
- Full 64×5760 decode shape against the float64 reference: all finite, maximum absolute error 0.0078125, zero tolerance violations.
- TPU v7x lowering: all four workloads returned `null` errors.
- Solution source scanner: passed.
- Fused decode tiles use only a few MiB of VMEM, below the 32 MiB default limit.

## Expected speed

- `gpt_oss_20b_gate_up_decode_b64`: approximately 2–4× faster than 0.639 ms, since fusion removes the large dequantized-weight HBM round trip and intermediate kernels.
- Both prefill workloads: approximately 1.0× baseline because they use the same XLA path.
