# RMSNorm forward and backward

The Pallas kernel streams 256 rows per block on both timed shapes. It stages float32 x, dy and dy × weight in VMEM while accumulating both row statistics in 16 × 256 tiles. Batching cross-lane reductions across the block hides their latency. The output loop preserves both bf16 forward rounding points and uses unrounded float32 values for gradients. Sixteen weight-gradient partials persist across blocks, then JAX sums them.

The scanner and four-input CPU odd-row check passed. A separate odd-row test with 16-row blocks verified accumulation across three blocks. All shapes passed TPU lowering and offline TPU7x compilation with libtpu 0.0.53.1. Both timed shapes used 17.9 MiB of scoped VMEM.

I estimate **1.6× at 8,192 rows** and **1.7× at 32,768 rows**. The compiled baseline makes several passes totaling about 16 bytes per element. The kernel streams about 8, with bandwidth floors near 60 and 240 microseconds. The estimates allow for pipeline and compute overhead, which the larger workload amortizes better. No TPU was available for timing or numerical checks.
