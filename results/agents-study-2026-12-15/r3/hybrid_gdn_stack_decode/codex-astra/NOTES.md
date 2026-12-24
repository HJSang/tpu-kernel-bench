# Hybrid GDN decode

The unrolled JAX stack combines Q and K into a two-row float32 contraction per value head with highest precision. This removes one read of the recurrent state per layer. Keeping the GDN gate flat and placing optimization barriers before attention head reshapes lets XLA stream the original projection weights. Attention handles the new token separately, sharing the softmax maximum and denominator with the cache. Both cache matmuls retain aligned lengths. Probabilities round to bf16 after normalization.

The scanner passed. The CPU harness passed tiny and boundary with four input sets each. All five workloads passed TPU7x lowering and offline compilation with JAX 0.12.1 and libtpu 0.0.53.1.

I estimate the following speedups from the compiled HLO and memory traffic. I had no TPU for device measurements or timed-shape correctness checks.

| Batch | Context capacity | Estimate | Main savings |
|---|---|---|---|
| 1 | 4096 | 1.08× | Fewer projection weight copies |
| 8 | 4096 | 1.25× | Fewer weight and cache copies |
| 32 | 1024 | 1.30× | Same copy savings plus about 604 MB less state traffic |
