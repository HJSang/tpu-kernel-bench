# Qwen3 decode on TPU v7x

The router builds an ascending list of active experts and a weight per expert and token. One Pallas program per active expert applies both projections to the small batch. This spends extra MXU work on zero-weight rows to avoid token gathers, scatters and repeated weight reads. The input and ordered bf16 sum stay in VMEM. Double-buffered weights need 18 MiB, with about 1.2 MiB more for the other blocks and scratch.

Attention masks both caches and includes the current token in the softmax separately to preserve aligned cache dimensions.

The source scan, TPU7x lowering for all shapes and four odd-batch CPU reference checks passed. I also checked shared expert routes with smaller matrices and attention with NaN padding.

Estimated speedups, assuming roughly uniform routing across tokens, are 3–5× for batch 8 and 4–6× for batch 64. About 52 and 126 expert weight reads replace 64 and 512 respectively, and both workloads avoid 128 separate route searches. No TPU was available to measure speed or verify final device compilation.
