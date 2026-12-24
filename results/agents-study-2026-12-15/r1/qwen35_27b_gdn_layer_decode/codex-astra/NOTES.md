Batch 8 keeps the baseline JAX path. I expect **1.00×** because the lowered operations match and the weight stream already accounts for most of the measured time.

Batch 64 uses a Pallas kernel for decay, prediction, the rank-one update and readout. Each query and key serves three consecutive value heads. Both float32 reductions use a tree over 8×128 tiles. The kernel streams the 192 MiB state once in and once out, with 6 MiB of double-buffered state blocks. The four convolution taps accumulate in float32. Dense projections stay in XLA.

I estimate **1.2–1.4×** at batch 64. Streaming the weights and state takes roughly 0.42 ms at 2.8 TB/s. Fusing the state operations should avoid intermediate HBM traffic, leaving room for vector operations and other layer costs within the 0.7531 ms baseline.

The scanner passed. The CPU harness passed all four odd-batch input sets using TPU interpret mode. All three workloads lowered for TPU7x. Hardware compilation, timed-shape correctness and speed remain unverified without a TPU.
