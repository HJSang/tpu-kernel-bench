Each Pallas program handles 128 tokens and all eight query heads sharing one KV head. It computes K @ Q.T over two consecutive key blocks. For offset j and local query i, it selects the current block when j <= i and the preceding block otherwise. The first block masks missing predecessors.

The kernel rounds selected dots to bf16, includes the learned sink in the float32 maximum and denominator, then splits probabilities back across both blocks for a single bf16 value product with float32 accumulation. Double-buffered blocks need about 1.26 MiB with 128-wide padding. There is no explicit scratch.

The solution scanner passed. All three shapes lowered for TPU v7x. The CPU harness passed all four 150-token input sets. A separate impulse test with different sinks per head matched the rounded analytic result exactly.

I estimate about 1.4× speedup at 4096 tokens and 1.4× at 8192. Both halve the softmax width, share KV loads, and keep scores on chip. These are estimates. I couldn't measure TPU scheduling, layout costs, or compiler spills here.
