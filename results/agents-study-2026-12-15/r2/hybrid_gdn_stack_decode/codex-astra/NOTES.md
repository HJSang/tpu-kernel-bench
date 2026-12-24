# Hybrid GDN decode

I kept the unrolled JAX stack. For batched decode, each cache matrix has one row per (token, KV head). All eight queries share the same matrix. A mask excludes the other KV head and unused slots. The current token contributes separately to the softmax maximum, denominator and weighted sum. Both probabilities round to bf16 after normalization.

This trades extra dot products for avoiding cache concatenation and head transposes. Each batch tile uses 8 MiB per cache operand on the timed shapes. The depthwise convolution uses four float32 vector products.

The source scanner passed. Both small workloads passed CPU checks, as did an extra small case with two KV heads. All five workloads lowered for TPU v7x.

| Workload | Estimated speedup | Reason |
| --- | --- | --- |
| B1, 4096 | 1.00× | Identical StableHLO to baseline |
| B8, 4096 | 1.15× | Less cache movement and aligned 8192-row dots |
| B32, 1024 | 1.10× | Same cache volume saved but more recurrent traffic |

No TPU was available for timing. The estimates depend on XLA's cache layout and fusion choices.
