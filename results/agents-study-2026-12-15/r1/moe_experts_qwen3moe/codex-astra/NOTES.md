# Qwen3 MoE experts

I sort routes by expert and token, carrying the float32 router weights. Two JAX ragged dots reuse each expert’s matrices across its rows, with float32 accumulation and bf16 rounding. Sorting grouped positions by token restores ascending expert order for seven sequential bf16 additions. No expert capacity limit is needed.

The solution scanner passed. All four 37-token CPU harness cases passed. I also checked routing with half and all tokens sharing eight experts. All five workloads lowered for TPU v7x.

## Estimated speedups over baseline

| Workload | Estimate | Reason |
|---|---:|---|
| 2048 uniform | 30–80× | About 128 routes share each expert’s 9 MiB of weights. |
| 8192 uniform | 50–150× | About 512 routes per expert improve matrix utilization. |
| 2048 skewed | 25–70× | Eight large groups reuse weights heavily, while smaller groups may underfill tiles. |
| Decode B64 | 3–7× | About four routes per expert share weights and avoid inner loop overhead. |

These estimates assume efficient XLA ragged dots and allow for sorting, gathers and intermediate traffic. TPU execution and timing remain unverified.
