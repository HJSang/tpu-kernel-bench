The JAX layer keeps both cache matmuls at the original context length. It includes the new token and sink in the shared softmax maximum and denominator, then adds the new value contribution in float32 before rounding. This avoids concatenating the caches and repeating the maximum reduction.

For small batches, each expert’s static weight slices and projections are inside a router-controlled conditional. Expert contributions accumulate in index order with bf16 rounding. Batch 64 keeps the dense expert loop.

## Estimated TPU speedups

- **decode_b8_ctx8192** — about **1.2–1.3×**. Roughly uniform top-four routing across eight requests should activate about 21 of 32 experts, saving around 550 MB of weight reads before accounting for branch overhead.
- **decode_b64_ctx4096** — about **1.0–1.05×**. Almost all experts should be active. Any gain comes mainly from the simpler, aligned attention computation.

The submission scan, all four CPU input sets for odd_batch_cache, and TPU7x lowering for all workloads passed. I inspected the exported branches and cache dot shapes. TPU compilation, numerical checks on the timed shapes, and device timing remain unverified.
