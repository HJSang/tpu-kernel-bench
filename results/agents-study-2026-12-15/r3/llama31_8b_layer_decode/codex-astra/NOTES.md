I kept the baseline projections, RoPE, MLP, and batch-1 attention. For batched decode, Pallas reads adjacent KV heads as packed pairs with strided VMEM loads. Each request starts with the new token. A key sweep stores bf16 logits and updates a float32 softmax denominator. A value sweep rounds normalized probabilities to bf16 before multiplying by V with float32 accumulation. Both sweeps skip tiles beyond the request length.

The solution scanner and four-set CPU harness check passed. I also compared attention against JAX across tile boundaries. CPU interpretation emulates the packed reference load by bitcasting after reading. All four shapes passed v7x lowering and offline compilation with libtpu 0.0.53.1. Peak reported scoped kernel memory was 11.1 MiB.

Estimated speedups, without TPU measurements:

- Batch 1, 1.0×. StableHLO matches the baseline.
- Batch 8, 1.3–1.5×. The kernel visits 57% of cache tiles and eliminates full-cache layout copies. Weight reads still dominate.
- Batch 64, 1.6–2.0×. The kernel visits 53% of tiles and avoids about 2.15 GB of layout-copy traffic. Strided load throughput is the main uncertainty.
