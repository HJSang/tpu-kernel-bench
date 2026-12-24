For batches up to eight, I compute the union of the tokens’ top-four routes. A JAX conditional skips both weight reads and projections for each unused expert. Active experts process the batch together, preserving ascending expert order and bf16 accumulation. Batch 64 retains the baseline graph.

The solution passed the static scan, the CPU harness on all four odd_batch_cache inputs, and TPU7x lowering on all three shapes. I checked that batch 8’s lowered StableHLO places both weight slices and matmuls inside each conditional. Batch 64’s StableHLO matches the baseline apart from source locations.

Expected speedups, unmeasured because no TPU was available:

- **decode_b8_ctx8192 — about 1.2×.** With independent uniform routes, 32 × (7/8)^8 ≈ 11 experts go unused, saving about 547 MB of weight reads. At 2.8 TB/s that represents 0.20 ms before branch and scheduling costs. Actual savings depend on routing overlap and XLA code generation.
- **decode_b64_ctx4096 — about 1.0×.** Almost every expert is expected to be active, so this shape has no conditional overhead.
