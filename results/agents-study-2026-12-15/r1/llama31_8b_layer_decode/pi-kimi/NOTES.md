Implemented `/work/solution.py` with the original JAX projection/MLP path and a Pallas ragged flash-attention kernel for batch 64. Each program handles eight query heads (two KV heads), uses 512-token cache tiles, asynchronous K/V copies, and stops at `seq_lens`; the new K/V token is folded into the final tile. This avoids cache concatenation and reading poison tails while preserving bf16 score and probability rounding. Batch 1 and batch 8 deliberately retain the baseline attention path because they are already dominated by weight streaming.

Checks completed:
- Solution scanner passes.
- CPU untimed correctness workload passes (`error: null`).
- TPU7x lowering passes all four workloads with null errors.
- Additional CPU interpret-mode tests covered empty, short, tile-boundary, multi-tile, and multi-batch attention; outputs matched the JAX path closely (maximum observed absolute difference below 0.001).
- Scratch VMEM is about 1 MiB, leaving ample room for temporaries under the 32 MiB default limit.

Expected device speed: batch 1 and batch 8 approximately 1.00x (same operations as baseline); batch 64 approximately 1.15–1.30x, primarily from reducing K/V traffic from the full 4096-token capacity to ragged lengths and eliminating large cache concatenations.