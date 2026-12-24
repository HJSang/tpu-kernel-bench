# Qwen3-MoE experts

Prefill packs expert IDs and route indices into int32 sort keys. Two
`lax.ragged_dot` projections share the resulting expert groups. A second
sort restores token order with each token's experts in ascending order.
For batches up to 64, dense batched matmuls process all tokens together
for each expert, then gather only the chosen outputs. Both paths use
float32 accumulation for projections and round each weighted term and
successive sum to bf16.

The scanner passed and all five shapes lowered for TPU7x. The CPU harness
passed all four 37-token inputs. I also checked the prefill path directly
against the reference on 37-token uniform and skewed inputs. Maximum
absolute errors were 0.00390625 and 0.0078125 respectively.

Estimated speedups without TPU measurements

| Workload | Speedup |
|---|---:|
| 2048 uniform | 25–80× |
| 8192 uniform | 50–150× |
| 2048 skewed | 25–80× |
| Decode 64 | 5–10× |

One full weight read costs roughly 0.43 ms at 2.8 TB/s. Decode targets
one pass. Prefill replaces thousands of per-route matrix reads with
grouped reuse, averaging 128 or 512 routes per expert. Actual gains
depend on XLA tiling, gathers and sorting.
