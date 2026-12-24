Implemented a fused Pallas TPU router for the 37-row and 8192-token shapes. It computes sigmoid scores once, finds each group’s top two with stable argmax/masking, selects four groups, then performs eight stable expert selections and gathers unbiased scores in the same kernel. This replaces three general top-k/sort operations and avoids intermediate HBM traffic. Prefill uses 32-row tiles; all live tiles are far below the 32 MiB VMEM limit.

The 64-token decode shape retains the baseline JAX implementation because its device time is only about 45 µs and avoiding any regression is preferable without local TPU timing.

Validation completed: the solution scanner passes; TPU v7x lowering reports no errors for every workload; CPU correctness passes all three workloads, including all four generated input sets per workload.

Expected timed results: decode approximately 1.0x baseline (same compiled operations); prefill substantially faster, plausibly 5–20x, because the baseline’s 5.089 ms is dominated by general top-k work while the fused kernel uses only fixed reductions and one pass over the input. Actual TPU speedup could not be measured in this CPU-only sandbox.
