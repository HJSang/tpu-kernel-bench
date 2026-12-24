I sort packed int32 route keys by expert and count routes for each of the 128 experts. Two JAX ragged dots reuse each expert’s weights across its selected rows. A second packed sort groups contributions by token, preserving expert order. Both projections accumulate in float32. SiLU, the hidden product, scaled outputs and successive additions round to bf16.

The scanner passed. All five shapes lowered for TPU7x with two grouped multiplies each. The CPU harness passed all four 37-token inputs. A small additional test matched exactly with shuffled slots, 120 empty experts and float32 router weights.

Estimated speedups over the supplied host timings, without TPU measurements:

| Workload | Speedup | Reason |
|---|---:|---|
| Uniform 2048 | 50× | 128 routes per expert on average amortize weight reads. |
| Uniform 8192 | 100× | 512 routes per expert improve MXU utilization. |
| Skewed 2048 | 45× | Hot experts reuse weights heavily, but smaller groups may underfill tiles. |
| Decode 64 | 4× | Four routes per expert still share weights and avoid the inner loop. |

These estimates depend on XLA’s ragged dot tiling and gather efficiency.
