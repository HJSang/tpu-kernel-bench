# LM head argmax

For Qwen batch 64, Pallas streams 27 vocabulary windows of 5,632 columns. Each uses two BF16 matrix products with FP32 accumulation and an FP32 sum. Double-buffered weights and partial sums use 28.875 MiB of scoped VMEM. Each column retains its winning score and earliest window base. The last window overlaps by 128 tokens. Taking the minimum matching token ID across columns resolves ties.

The scanner, untimed CPU harness, TPU7x lowering, and offline compilation with libtpu 0.0.53.1 passed. On a reduced 16,768-token vocabulary, TPU interpret mode matched all 64 float64-derived IDs and passed targeted tie, tail, negative-score, and precision tests.

Expected speedups are estimates without TPU measurements.

| Workload | Speedup | Reason |
|---|---:|---|
| Qwen batch 1 | 1.00× | Unchanged JAX baseline |
| Qwen batch 64 | ~1.06× | 54 larger weight transfers versus 90 in the fused baseline, with simpler per-column comparisons. Assumes roughly 3.05 TB/s effective bandwidth. |
| Llama batch 64 | 1.00× | Unchanged JAX baseline |
