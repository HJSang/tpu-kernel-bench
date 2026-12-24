# sparse_mla_fwd

One Pallas TPU kernel, grid over sequences, with no per-row gather:
- Per sequence, DMA only the pages up to its largest selected position (in 16-page chunks). Double-buffered: the next sequence loads while this one computes.
- Dequant once per sequence: exact FP8 E4M3 × E8M0 → BF16 using integer bit operations (subnormals exact). The scales need one lane roll; RoPE goes into lanes 64..127 by rolls.
- Mask = log(count of each position in the token's top-k), from one one-hot MXU matmul per token. Duplicates sum like the reference; -1 is dropped.
- Two passes over chunks (logits+max, then exp and P@V). The SWA/sink merge is folded into (M0, L0, s0). Blocks are 8 tokens for prefill, 1 for decode.
- Tiny H=4 shapes use the XLA baseline.

Checked: CPU interpret on both timed shapes plus padding, empty, duplicate and multi-token cases (worst err/limit 0.29). The harness check, lower_check and scan all pass. Not checked: Mosaic-only rules and real TPU timing.

Expected speedup (estimate, untimed): decode about 2–3× (dequant of about 8K rows dominates); mixed about 3–4× (about 4.9K rows dequantized instead of 30K gathered).
