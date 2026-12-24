# qwen3_30b_a3b_layer_decode

Approach:
- Norms, projections, RoPE, `wo` and routing are plain JAX, the same as the baseline.
- Attention: Pallas flash-decode, grid (batch, 1024-token chunks). Scalar-prefetched seq_lens clamp the KV index map, so chunks past `seq_len` are never DMA'd or computed. The new K/V seeds the online softmax, so there is no full-cache concat copy.
- MoE: one Pallas kernel over a 128-step expert grid with a scalar-prefetched sorted list of used experts. Each used expert's weights stream from HBM once (double-buffered, ~19 MB VMEM) and are applied to all tokens, with zero weight for tokens that didn't select it. bf16 accumulation is in ascending expert order, exactly as the reference does it. Unused experts cost no DMA.

Checked: the CPU harness passes; lower_check gives no errors; multi-chunk attention with poison matches dense attention.

Expected: b8 reads ~64 experts × 9.4 MB ≈ 0.6 GB, about 0.3 ms versus 3.45 ms (~10x). b64 reads all 1.2 GB of experts once, plus KV, about 0.6 ms versus 8.6 ms (~14x). The baseline re-reads expert weights for every (token, expert) pair.
