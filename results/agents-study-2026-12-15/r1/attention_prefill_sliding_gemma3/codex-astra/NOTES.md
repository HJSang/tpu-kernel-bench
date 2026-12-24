The Pallas kernel processes 128 queries against 1,152 contiguous keys, clamping the slice start at zero. An unsigned lag comparison enforces both window edges. Each tile contains all valid keys for its queries, so it can compute the full float32 softmax and round probabilities to bf16 before the value matmul. It also rounds the raw and scaled scores separately.

Consecutive tiles share a K/V head in VMEM. At 8,192 tokens, double buffering K, V, Q and output takes 8.125 MiB. A float32 score tile takes 0.5625 MiB.

The scanner passed. Both 1,100-token workloads passed the CPU harness on all four input sets. All workloads lowered for TPU7x. I separately checked slice bounds and mask membership for every query position at all three lengths.

I expect roughly 2× at 4,096 tokens and 4× at 8,192. The kernel computes 3.56× and 7.11× fewer scores respectively, with some savings offset by transposes and tile overhead. These estimates are unmeasured because no TPU was available.
