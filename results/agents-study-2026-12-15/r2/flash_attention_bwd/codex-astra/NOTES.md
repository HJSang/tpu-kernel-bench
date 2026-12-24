# Causal attention backward

At length 4096, the JAX implementation visits 512-query blocks in reverse order. Each block computes a stable softmax over the key prefix ending at its last query, masking only positions above the diagonal. The row correction is the float32 sum of P times dP. All matmuls accumulate in float32. Once a key block has received every contribution, its gradients are scaled as needed and stored in bfloat16.

The solution scanner passed. All five workloads lowered for TPU v7x. Both small workloads exercised the blocked code with 128-query blocks and passed the CPU harness plus 32 additional input sets each.

| Workload | Estimated speedup | Basis |
| --- | --- | --- |
| b4_s1024 | 1.0× | Same StableHLO operations as baseline |
| b1_s2048 | 1.0× | Same StableHLO operations as baseline |
| b1_s4096 | ~2× | 43.75% fewer pairs and 8× smaller largest score tensor |

These are projections without TPU measurements. At 4096, smaller intermediates should ease memory pressure, though repeated key/value reads and gradient additions cost extra bandwidth.
