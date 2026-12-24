# Approach

- **MoE (dominant cost)**: one Pallas kernel streams each *active* expert's weights from HBM exactly once
  (the baseline re-reads 9 MB per (token, expert) pair). Active expert ids (ascending) + count are
  scalar-prefetched; grid = (min(E, B*8) steps, 2 intermediate chunks of 384). Padded steps repeat the
  last block index, so no DMA. Every expert runs on all B tokens (MXU is cheap at B<=64), and the
  dense routing-weight column (0 for unselected tokens) is applied, so bf16 accumulation in ascending
  expert order matches the contract exactly (adding bf16 zero is exact). Residual add fused.
- **Attention**: Pallas flash-decode kernel over the cache viewed as [B, C*4, 128]; all 32 heads
  scored against all rows with a head-match bias mask; blocks past `seq_lens[b]` are neither DMA'd
  (clamped index map) nor computed; the new token's K/V seed the online softmax. No cache concat.
- Projections / norms / RoPE / router in plain XLA (small).

# Checked

CPU interpret correctness (harness odd_batch, plus own comparison vs reference on b8), TPU v7x lowering
for all workloads, scan_solution.

# Expected speed

b8: ~52 active experts x 9.4 MB ~ 0.49 GB -> ~0.2 ms + attention/proj ~0.05 ms vs 3.45 ms (~10x+).
b64: all 128 experts 1.2 GB -> ~0.45 ms + valid KV ~0.13 GB ~0.06 ms vs 8.63 ms (~10x+).
