Implemented a fused Pallas TPU kernel for the 8192-row prefill. It processes 64 rows per block, converts activations and weights to float32, computes the row-wise sum of squares with a constant reciprocal, applies `rsqrt`, and casts only the final weighted product to bf16. Input and output are each touched once; 64-row blocks amortize weight loads and block-control overhead. The scoped VMEM limit is explicitly 64 MiB, while the block’s live storage is only a small fraction of that.

The 37-row and 64-row cases retain the exact plain-JAX baseline path. In particular, decode is already just 3.408 us, so this avoids risking a regression for negligible potential gain.

Checks completed: the supplied CPU correctness command passes (`odd_rows` error is null); the Pallas arithmetic also passed that check before the small-shape baseline branch was added; TPU v7x lowering reports null errors for all three workloads; and `scan_solution.py` reports no violations.

Expected speedup: decode approximately 1.00x because it uses the same baseline computation. Prefill approximately 1.1–1.25x: its 160 MiB of activation input/output traffic has a roughly 60 us HBM floor versus the 82.3 us baseline, leaving room for improved streaming and reduction scheduling. No TPU timing was available locally.
