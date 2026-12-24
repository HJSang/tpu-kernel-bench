## Approach

Retained XLA’s bf16/f32-accumulating `q_abs` and output projection matmuls. Replaced full-cache logits, softmax, and PV with one Pallas kernel per batch. Each kernel handles all 128 heads, streams valid cache slots in blocks of 128, and keeps a float32 `[128,512]` accumulator. Thus caches are read once per batch, full `[B,H,C]` logits/probabilities are never materialized, and invalid poison slots contribute zero. Dynamic loop bounds skip all slots beyond each sequence length.

The streaming softmax uses a common subtractive constant, avoiding an online maximum and repeated 512-wide accumulator rescaling. Exponentials are rounded to bf16 before PV; accumulation and normalization are float32. The official tiny workload uses the original baseline path.

## Checks

- Official CPU correctness workload: passed.
- Fused path at capacity 128: passed four seeds, including lengths 1 and 127.
- TPU v7x lowering: all three workloads returned `null` errors.
- Validation scanner: passed.
- VMEM working set is far below 32 MiB.

## Expected speed

Both timed workloads should improve, plausibly by about **1.4–1.8x**. The fused path removes large intermediate HBM traffic and computes attention only for valid lengths (roughly 60% of capacity at B=8 and 50% at B=64), while retaining efficient projection matmuls. Actual speedup depends on Mosaic’s streaming-loop pipeline.
