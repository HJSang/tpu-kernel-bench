The Pallas kernel computes 128 query rows against 1,152 contiguous keys. Adjacent query heads share a KV tile. Nine additive masks cover the expanding prefix and the fixed sliding window. The full row fits in one tile, so the kernel can round QK and scaled scores to bf16, normalize in float32, and round probabilities to bf16 before multiplying by V. Both matmuls accumulate in float32.

Double-buffered Q, K, V, bias and output blocks total 2.375 MiB. Each float32 score-sized intermediate costs 0.5625 MiB. There is no explicit scratch.

The solution scanner passed. Both small workloads passed the CPU harness in TPU interpret mode with four input sets each. All workloads passed TPU7x lowering. I also verified the allowed key interval for every row at all three lengths.

I estimate roughly 2× speedup at 4,096 tokens and 4× at 8,192. The kernel computes 28.1% and 14.1% of dense scores respectively, with some overhead for transposes, overlapping KV reads and smaller matmuls. TPU compilation and timing remain unverified.
