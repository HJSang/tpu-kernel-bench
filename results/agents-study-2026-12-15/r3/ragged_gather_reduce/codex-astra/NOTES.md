# Ragged gather-reduce

The TPU path uses all 32 SparseCore vector subcores. On timed shapes each owns a token range and either 896 or 1024 columns. Indirect loads fetch row pairs. Bit shifts and masks extract exact FP32 values. Both kernels accumulate in FP32 and pack adjacent BF16 output rows.

Both untimed controls passed the CPU harness using JAX emulation. A separate NumPy simulation of the kernel loops matched the JAX baseline on 32 small cases. The scanner passed. All five shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

## Projected speedups over shipped

| Workload | Estimate | Reason |
|---|---:|---|
| public_two_route_8192 | 1.8× | Direct register sums remove sorting, accumulator clearing and scatter. |
| public_generic_7168 | 1.5× | Local compressed stores replace the sort and four metadata gathers. Contiguous adds simplify addressing. |
| qwen3_5_397b_tp8_prefill_8192 | 1.7× | Reusing weights and shifts across 128 columns and using flat accumulator offsets cut inner-loop instruction bundles per vector by over half. |

No TPU was available. These estimates discount instruction savings for unchanged random HBM traffic and DMA stalls.
