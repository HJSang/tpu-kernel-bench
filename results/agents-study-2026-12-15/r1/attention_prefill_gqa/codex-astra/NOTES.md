# Causal grouped-query prefill

I used JAX batched matrix multiplies. Each batch item and KV head forms one batch entry, with its consecutive query heads stacked along the row dimension. Each query block reads keys and values only through its last position. A causal mask handles the remaining future positions. Every row uses one float32 softmax with bf16 scores and probabilities, as in the baseline.

I expect the following speedups on v7x.

| Workload | Query blocks | Fewer score elements | Estimated speedup |
| --- | ---: | ---: | ---: |
| Llama 2048 | 4 | 37.5% | 1.4× |
| Llama 8192 | 8 | 43.75% | 1.5× |
| Qwen batch 4, 2048 | 8 | 43.75% | 1.5× |

Both matrix multiplies and softmax benefit from skipping future blocks. Grouping keeps at least 2048 rows per timed matrix multiply. The estimates allow for layout changes and slicing. TPU timing was unavailable.

The scanner, four odd-length CPU checks, and TPU7x lowering for every workload passed. Small four- and eight-block CPU comparisons against the unsplit baseline also passed within tolerance.
