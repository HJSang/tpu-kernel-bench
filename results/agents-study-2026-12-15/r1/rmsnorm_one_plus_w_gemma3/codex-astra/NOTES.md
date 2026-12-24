# Gemma 3 RMSNorm

For 128-wide heads, each Pallas program streams 1,024 rows in eight 128×128 tiles. Transposing each tile puts independent heads in the lanes. Four partial sums shorten the addition chains, and one vector rsqrt handles 128 heads. The kernel transposes normalized values back for the weight multiply. Arithmetic stays in float32 through the final multiply. Double-buffered input and output blocks use 1 MiB total, plus a small weight buffer.

The source scan, untimed CPU harness and TPU7x lowering for all four shapes passed. A single tile in TPU interpret mode matched the rounded float64 formula on four small inputs including zero and near-zero rows. No TPU was available for timing or final device compilation.

| Timed workload | Expected speedup | Reason |
|---|---|---|
| gemma3_27b_decode_b64 | 1.00× | Same StableHLO operations as baseline |
| gemma3_27b_prefill_8192 | 1.00× | Same StableHLO operations as baseline |
| gemma3_27b_qk_norm_prefill_2048 | 1.3–1.7× | Fewer cross-lane reductions and reciprocal square roots should outweigh the two tile transposes. |
