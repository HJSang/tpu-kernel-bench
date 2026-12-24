The 4096-token Pallas kernel keeps K, V and their float32 gradient accumulators in VMEM for one head. Each 256-query block visits only its causal prefix. It finds the softmax maximum, accumulates the denominator and weighted probability cotangent, then forms all three gradients. This avoids computing the forward output. Float32 scratch and double-buffered operands total 20.375 MiB.

Expected speedups relative to the fastest baseline

- b4_s1024 and b1_s2048 each about 1.00×. I retained the JAX VJP and verified matching TPU StableHLO operations.
- b1_s4096 roughly 2×. The kernel processes 136 of 256 tile pairs per head and keeps score and cotangent matrices out of HBM. Loop overhead and MXU utilization are the main uncertainties.

The static scan passed. All five workloads lowered for TPU v7x. Both small workloads passed the CPU harness on four input sets each. I also tested both with zero padding to exercise 256-wide tiles on a second seed. No TPU was available to confirm compilation or measure speed.
