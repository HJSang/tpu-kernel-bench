I kept the dense projections in XLA. For batches 3 and 64 a Pallas kernel streams one batch row at a time. It expands each normalized key and query from one shared 8×128 tile for three value heads. Decay, prediction, the rank-one update and the query reduction stay in float32. The double-buffered state blocks use 12 MiB of VMEM. With the other blocks padded to whole tiles the total stays under 13 MiB before compiler spills.

The submission scanner passed. All three shapes lowered for TPU7x. The CPU harness passed all four batch-3 input sets with TPU interpretation, exercising the fused kernel.

Estimated speedups on one TensorCore

- **Batch 8 — 1.00×.** The StableHLO matched the baseline exactly. Its 24 MiB state fits on chip.
- **Batch 64 — about 1.25×.** The 192 MiB state exceeds VMEM. Fusion limits state traffic to one read and one write, about 0.144 ms at 2.8 TB/s before compute and pipeline overhead. The dense weights still cost roughly 0.27 ms to stream.

No TPU was available to check final compilation or measure timings.
