I kept the JAX norms, RoPE, dense projections and SwiGLU. A Pallas kernel handles eight heads per request. It puts the new token first, reads the sequence length from scalar memory and projects only the needed 512-token tiles. Transposed projections keep time on vector lanes. K and V round to bf16 separately. Softmax spans the full valid sequence before probability rounding. The kernel exports 128 float32 partial sums per channel for the final reduction.

Double-buffered blocks plus explicit scratch use about 15.5 MiB. Expanded K and V stay on chip.

The solution scanner, CPU harness (four small inputs) and TPU v7x lowering for all three shapes passed. A separate eight-head CPU test covered partial and full caches across multiple tiles.

I estimate 1.8× for batch 8 and 2.1× for batch 32. Including tile padding, the kernel projects 52% and 45% of baseline positions respectively, and avoids writing expanded KV to HBM. Fixed weight traffic matters more at batch 8. No TPU was available to verify compilation, timing or timed-workload accuracy.
