# MoE decode

Each layer routes on float32 logits and normalizes the selected logits. A Pallas grid streams each active expert once, double-buffering its gate, up and down weights (18 MiB total). It processes the batch together and accumulates weighted outputs in VMEM. Three stacked bf16 significand parts preserve the float32 activation for each bf16 weight multiply, with float32 accumulation. Attention handles the rounded new token separately under the same softmax to avoid appending to the cache.

The source scan, both untimed CPU harness workloads and TPU7x lowering for all five workloads passed. I also checked single rows of the tiny case, multiple tiles on small inputs, and exact reconstruction of every float32 significand in [1, 2).

Estimated speedups assume about 0.8 TB/s effective expert throughput plus 1–2 ms for other work. No TPU compilation or timing was available.

| Batch | Expected speedup | Reason |
|---|---|---|
| 1 | 4× | Directly stream eight experts per layer without materializing gathers |
| 8 | 2× | About 52 distinct experts per layer for 64 selections |
| 32 | 2.2× | About 112 distinct experts per layer for 256 selections |
