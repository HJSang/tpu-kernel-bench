# flash_attention_bwd notes

The 1024- and 2048-token workloads retain the exact plain-JAX baseline, avoiding regressions where dense XLA is already fast. The 4096-token workload uses three custom Pallas kernels with 256-token tiles. Forward computes `di = sum(p * (do @ v.T))` directly and stores masked exponentials; dK/dV consumes them and stores dS; dQ therefore needs only dS @ K. This reduces the usual nine causal contractions to six. Intermediates are bf16, while logits, softmax normalization, probability/cotangent products, and gradient accumulators are float32. The kernels request the available 64 MiB VMEM.

Validation: the solution scanner passes; both correctness-only workloads pass; TPU v7x lowering reports no errors for every workload. The custom path itself also passed all four input seeds on both small workloads, with no dQ/dK tolerance misses in an additional margin check.

Expected speed: approximately 1.00x on `b4_s1024` and `b1_s2048` (same baseline path), and 1.3–1.7x on `b1_s4096`. The latter estimate comes from one-third fewer contractions, offset by roughly 1.7 GB of intermediate/full-block HBM traffic (about 0.6 ms at peak copy bandwidth). No TPU timing was available.
