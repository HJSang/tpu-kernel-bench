The Pallas kernel visits query tiles in reverse causal order. Each tile computes a stable softmax and the correction sum(P * dP) directly, avoiding a forward output and repeated score computations. After processing query tile i, no remaining query can affect key tile i, so all three gradients for i can be written together. Reductions and dot accumulations use float32.

At 4096 tokens, the 256-query tile uses 12 MiB of float32 scratch and 4.625 MiB of double-buffered inputs and outputs.

Expected speedups over the fastest baseline

- b4_s1024 and b1_s2048 each ~1.0×. I retained the dense JAX VJP and verified matching TPU StableHLO apart from source locations.
- b1_s4096 roughly 1.5–2.5×. Each head processes 136 of 256 score tiles and keeps scores, dP and gradient accumulators in VMEM, avoiding quadratic HBM traffic.

The scanner passed. Both untimed workloads passed the CPU interpret harness and all five workloads lowered for TPU7x. No TPU was available to verify final compilation, timed-shape correctness or speed.
