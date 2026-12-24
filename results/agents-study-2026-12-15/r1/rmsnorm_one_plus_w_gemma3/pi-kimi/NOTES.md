## Approach

The large hidden-size prefill and q/k-norm shapes use a fused Pallas TPU kernel. Each program loads a full-hidden row tile, performs the square/sum, rsqrt, normalization, and `(1 + weight)` multiplication in float32, and rounds only the final result to bf16. Tiles are 128 rows for `(8192, 5376)` and 1024 rows for `(65536, 128)`, giving 64 programs per call, small repeated-weight traffic, and comfortable VMEM use. The tiny decode and irregular correctness shape retain the plain-JAX baseline path to avoid a possible launch overhead regression.

## Checks

- Static solution scan: passed.
- TPU v7x lowering at every workload shape: passed.
- CPU correctness, all four workloads and all four harness input sets: passed.
- Additional direct numerical checks of the Pallas path: passed.

## Expected speed

- `gemma3_27b_decode_b64`: **1.0x** (baseline retained deliberately).
- `gemma3_27b_prefill_8192`: approximately **1.1–1.25x**, by reducing reduction/normalization overhead toward the HBM-copy bound.
- `gemma3_27b_qk_norm_prefill_2048`: approximately **1.8–2.6x**; the baseline is far above the roughly 12 µs HBM traffic bound, while the fused kernel avoids intermediate HBM tensors and uses large row tiles.
