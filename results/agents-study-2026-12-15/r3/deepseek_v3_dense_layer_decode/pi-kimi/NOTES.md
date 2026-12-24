## Approach

Replaced unabsorbed per-head attention with absorbed MLA attention. The NoPE query is projected through each head’s K weight, attention is performed directly in the 512-dimensional latent space, and the weighted latent context is projected through each head’s V weight. This removes the dominant expansion of every cached latent into 128 separate 256-wide K/V heads. Cache and new-token terms are computed separately, avoiding full-cache concatenation and retaining aligned 4096-position matmuls. Dense projections, RMSNorm, YaRN RoPE, softmax rounding, MLP, and residual paths retain the baseline’s bf16/float32 precision points.

## Checks

- `scan_solution.py`: passed.
- CPU correctness-only harness workload: passed.
- TPU v7x lowering at all three workload shapes: all errors `null`.
- Additional independent float64-reference checks at both timed shapes: passed with zero out-of-tolerance elements.

## Expected speed

No TPU is available for measurement. I expect roughly **1.5–2× on decode_b8_ctx4096** and **2.5–4× on decode_b32_ctx4096**. The absorbed formulation removes approximately 1.1 and 4.4 TFLOPs of cached K/V expansion work respectively, plus its large expanded-KV traffic, while adding only small latent-space score/context matmuls. Dense projection and MLP work remains unchanged.
