I used JAX with an analytic VJP. A masked reduction selects each target logit while XLA computes the stable softmax normalizer. Both gradient products use softmax minus the label indicator. The loss, reductions and dot accumulations use FP32, and the gradients return in BF16.

The submission scan passed. The CPU harness passed all four input sets on each of the three untimed workloads, including saturated logits. All five shapes passed TPU7x lowering and offline compilation with libtpu 0.0.53.1.

I estimated speedups from the compiled operations and their static cycle counts.

- **tokamax_small** — about **1.4–1.6×**. Removing the gather saves substantial work. An optimization barrier keeps the 8 MiB exponential matrix in VMEM for both gradient products.
- **public_medium_smoke** — about **1.1–1.2×**. XLA recomputes exponentials inside the gradient products. Eliminating the full log-probability write and gather cuts compiled temporary HBM storage from about 128 to 64 MiB.

No TPU was available for device correctness checks or timing.
