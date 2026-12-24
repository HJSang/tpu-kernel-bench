## Approach

Kept the baseline JAX implementation for normalization, projections, RoPE, residuals, and MLP, including its bf16 rounding points. Replaced dense per-head attention with a custom Pallas banded FlashAttention kernel. Each 128-token query tile visits only the nine 128-token KV tiles that can intersect its causal 1024-token window. The kernel directly maps two query heads to one KV head, avoiding K/V replication, and uses float32 online softmax/accumulation with bf16 score, probability, and output rounding. Ragged inputs are explicitly zero-padded to whole tiles; timed shapes need no padding.

## Checks

- CPU harness, `odd_tokens_window`, all four generated input sets: passed (`error: null`).
- TPU v7x lowering at 1100, 4096, and 8192 tokens: all errors `null`.
- Solution validation scanner: passed.
- Scoped scratch is only three 128x128 float32 tiles (192 KiB), plus small I/O tiles, comfortably below VMEM limits.

## Expected speed

No TPU is available locally, so these are estimates. `prefill_4096`: approximately 1.2–1.5x. `prefill_8192`: approximately 1.5–2.0x. The larger workload should gain more because the baseline’s dense attention work and score traffic grow quadratically, while the replacement’s attention grows linearly; projection and MLP work is unchanged.
