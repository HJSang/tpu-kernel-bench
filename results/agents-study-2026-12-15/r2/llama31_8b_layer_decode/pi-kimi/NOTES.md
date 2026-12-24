## Approach

I retained the baseline’s XLA bf16/float32 projections, norms, RoPE, residual, and MLP. For the batch-64/capacity-4096 workload (and the small correctness shape), attention uses a custom Pallas decode flash kernel. It reads K/V directly from the existing caches, includes the new K/V without concatenating caches, masks poison dynamically, double-buffers 512-token K/V tiles, and keeps online softmax/output accumulators in float32. QK and PV use bf16 MXU inputs with float32 accumulation. The batch-1 and batch-8 timed paths intentionally retain the baseline attention because their smaller potential gains do not justify regression risk.

## Checks

- `scan_solution.py`: passed.
- CPU harness, correctness-only workload: passed all four input sets with seeds 0 and 137, including empty, partial, and full caches.
- `lower_check` for TPU7x: all four workload shapes returned `null` errors.
- Kernel scratch is well below 32 MiB (about 0.5 MiB of explicit double-buffered K/V storage plus small tiles).

## Expected TPU performance

- batch 1: approximately 1.0x (baseline path).
- batch 8: approximately 1.0x (baseline path).
- batch 64: approximately 1.35–1.7x. The kernel avoids roughly a gigabyte of cache-concatenation traffic and score/probability materialization, and skips unused poisoned cache slots (about half on average), while leaving the tuned dense matmuls unchanged.
