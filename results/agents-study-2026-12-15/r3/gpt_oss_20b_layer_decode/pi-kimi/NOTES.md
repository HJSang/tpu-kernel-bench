Implemented two optimizations over the plain JAX baseline.

1. A specialized Pallas TPU flash-attention kernel for decode GQA. It tiles the context by 128, carries online softmax state over the sequential tile axis, includes per-query-head sinks, injects the new K/V token, and skips tiles beyond each request’s length. Invalid K/V lanes are zeroed before MXU operations. The small capacity-64 shape uses 64-wide tiles to avoid out-of-bounds reads. Scratch is only a few KiB per program, well below the VMEM limit.
2. Each MoE expert is wrapped in a device conditional, bypassing both large expert projections when no token routes to it. This preserves expert accumulation order and baseline rounding.

Validated with the supplied four-input-set CPU correctness check (`error: null`), direct attention comparison (maximum absolute error about 0.0156), TPU v7x lowering on every workload (all errors null), and the solution scanner.

Expected speedup: roughly 1.2–1.5x on decode_b8_ctx8192, primarily because only about 20 of 32 experts are typically active, with additional attention savings. Roughly 1.05–1.25x on decode_b64_ctx4096, primarily from avoiding attention work on unused cache positions; nearly all experts remain active at batch 64. Actual gains depend on XLA’s transpose and conditional code generation.