# Approach

Kept the baseline’s precision-sensitive normalization, RoPE, attention, and routing path. Replaced its dynamic per-expert/per-token MoE loops with two Pallas MegaBlocks grouped matmuls. The `8 * batch` token-expert pairs are stably sorted by expert, gathered into contiguous rows, and processed with `group_sizes`; contributions are scaled and scattered back in ascending expert order. Empty experts consume no matmul tiles or weight bandwidth. Tiles use eight rows and large K/N blocks (maximum weight block about 1 MiB before buffering), fitting comfortably in scoped VMEM.

# Checks

- `scan_solution.py`: passed.
- CPU harness, all four input sets of `odd_batch`: passed (`error: null`).
- TPU7x lowering: passed for `odd_batch`, batch 8/context 4096, and batch 64/context 2048.

# Expected speed

Expect approximately 2–4x on batch 8 and 3–5x on batch 64, with the larger gain at batch 64. The baseline executes a tiny vector matmul separately for every selected token; this implementation uses grouped matrix tiles, avoids inactive experts, and removes the nested dynamic token loops. Attention and projection work remains unchanged, so actual gains will be limited by that retained path.
