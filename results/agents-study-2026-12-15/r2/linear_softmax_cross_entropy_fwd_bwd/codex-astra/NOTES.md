I used JAX with an analytic gradient. The loss sums log normalizers minus selected logits after subtracting each row maximum. A class mask lets XLA reduce the target logits and exponential sums together, avoiding a gather from a full log-probability matrix. Both gradient matmuls use softmax minus that mask. Accumulation is FP32, with extra product precision for small hidden dimensions to protect against cancellation in the saturated case.

The scanner passed. All three untimed workloads passed the CPU harness on four inputs each. All five shapes passed TPU7x lowering and offline compilation with JAX 0.12.1 and libtpu 0.0.53.1.

These are estimates from compiler profiles, without TPU measurements.

- **tokamax_small** — About 1.5×. Putting tokens in the minor dimension improves the reductions, and removing the gather saves substantial work. Summed static cycle estimates fell from 43.7k to 25.3k.
- **public_medium_smoke** — About 1.1–1.2×. Eliminating a 64 MiB temporary avoids a full matrix write while keeping the same three large matmuls. Estimated cycles fell from 340k to 296k.
