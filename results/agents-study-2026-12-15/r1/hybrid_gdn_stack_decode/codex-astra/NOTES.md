I kept the unrolled GDN and MLP path. For batched attention, I fold the cache's token and KV-head axes together. All eight query heads use one batched dot per projection. A mask shared across layers selects the relevant head and valid positions. The current token participates in the softmax maximum and denominator, with its bf16 probability applied separately.

Estimated speedups, unmeasured on TPU

- B1, 4096 slots — 1.00×. Its lowered StableHLO matches the baseline.
- B8, 4096 slots — 1.15×. Avoiding cache concatenation and head transposition should outweigh computing extra masked scores. Both cache dots now use 8192 aligned rows.
- B32, 1024 slots — 1.10×. Similar cache volume and 2048 aligned rows, with more time spent on unchanged recurrent states.

The scanner passed. Both supplied CPU checks and a small two-KV-head variant passed four input sets each. All five workloads lowered for TPU7x. I verified the batched dot shapes and absence of cache concatenations in StableHLO. Actual speed depends on XLA's cache layout and fusion choices.
