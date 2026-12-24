## Approach

- Replaced the dense 32-expert loop with top-4 routes sorted by expert and Megablox grouped matmuls. Timed shapes use one large M tile, so every active expert’s weights are streamed once; batch 8 also skips experts selected by no token. Accumulation is FP32 and grouped outputs are BF16.
- Kept the new K/V token separate from the caches, eliminating two capacity-sized concatenations. Softmax combines cached, new-token, and sink logits through a common maximum and denominator.
- CPU checking uses an equivalent dense MoE fallback because full Pallas interpretation is prohibitively slow; the TPU path is grouped Pallas.

## Checks

- The supplied small-workload harness passes all four input sets.
- `lower_check` reports `null` for every workload at TPU7x.
- The solution scanner passes.
- Standalone grouped-matmul tests covered empty, unaligned, and multi-row groups.

## Expected speed

- **decode_b8_ctx8192:** about **1.25–1.45x**. Roughly 21 of 32 experts are active for random routing, reducing expert-weight traffic by about one third; cache-concat removal also helps.
- **decode_b64_ctx4096:** about **1.05–1.15x**. Nearly all experts remain active, so the main gain is avoiding full K/V cache copies and reducing irrelevant expert token work. Large tiles prevent grouped-matmul weight reloads.
