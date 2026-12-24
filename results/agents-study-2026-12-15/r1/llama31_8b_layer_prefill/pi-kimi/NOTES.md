## Approach

Kept the baseline’s XLA bf16 projections, RMSNorm, RoPE, residual, and MLP paths. For sequence lengths divisible by 512, replaced materialized causal attention with Splash Attention’s native grouped-query TPU kernel (32 query heads sharing 8 K/V heads). It uses 512×512 tiles with 128-wide compute subtiles and skips fully masked blocks. The attention scale is folded into Q in bf16. The original dense baseline remains for the 19-token workload.

## Checks

- `scan_solution.py`: passed.
- `lower_check` on all three workloads for TPU7x: all errors null.
- Official untimed harness workload: passed.
- Additional oracle comparisons at 128, 256, and 512 tokens, including four input sets at 256/512: all passed; K/V retain the baseline path.

## Expected speed

- **2048:** modest improvement, approximately **1.05–1.2×**, since projections/MLP dominate but flash attention avoids score materialization and reduces causal work.
- **8192:** approximately **1.4–1.8×**, by eliminating the very large score/probability tensors, avoiding their HBM traffic and full dense softmax, computing only causal tiles, and reusing larger K/V tiles.

Actual TPU timing was unavailable in this sandbox.
