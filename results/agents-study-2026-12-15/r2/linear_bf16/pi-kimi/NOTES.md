## Approach

Kept the plain XLA `jnp.dot(..., preferred_element_type=float32)` path for the odd shape and four workloads where the supplied baseline is already near MXU or memory-bandwidth limits. Specialized only `64 x 4096 -> 4096` decode with a Pallas TPU GEMM.

The decode kernel uses one output tile and four pipelined K steps of 1024. Each 1024 x 4096 bf16 weight block is a contiguous 8 MiB transfer; double-buffered weights, activations, the f32 accumulator, and output require roughly 18 MiB VMEM. The single row tile avoids reloading activations across column tiles, and the output is stored only after the final reduction step.

## Checks

- Static solution scanner: passed.
- CPU correctness-only workload: passed with `error: null`.
- Full-shape decode versus XLA bf16 GEMM: matching shape/dtype, only small accumulation-order differences (maximum 0.0078125).
- TPU v7x lowering: all six workloads returned `null` errors.

## Expected performance

No material change on the four baseline-path workloads. On Llama o_proj decode, expect approximately 1.1–1.25x from contiguous weight streaming and removal of intermediate output stores; the baseline leaves some headroom to the roughly 12 us HBM lower bound. No speedup is expected on Qwen decode, whose baseline already streams its much larger weight matrix efficiently.
