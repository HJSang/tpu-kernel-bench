## Approach

The T=1, E=896 workload retains the shipped rank formulation, which avoids a serial top-k chain. For multi-token workloads, each selection round now uses `lax.argmax`, lowered by Pallas to the native TPU `reduce_index` operation. This replaces the shipped pair of full-row reductions (`max` for the value, then `min` for the tie-breaking packed key) with one index reduction while preserving lowest-ID tie breaking. Selected indices are concatenated once, and a native bounded batch gather obtains unbiased scores before FP32 renormalization and scaling. Sigmoid and BF16 rounding are unchanged.

## Validation

- Full CPU harness correctness passed on all six workloads and all four input sets.
- TPU v7x lowering passed with `null` errors for every workload.
- The solution scanner passed.
- The kernel requests 8 MiB VMEM; its live blocks are comfortably below that limit.

## Expected speed

No physical TPU was available, so these are estimates. T=1 should remain approximately **1.0x** (0.0034 ms). T=16 and T=64 should be approximately **1.4–1.8x** faster (roughly 0.0038–0.0049 ms and 0.0043–0.0055 ms), primarily from halving the 16 serial reduction rounds; the direct gather also removes packed-key construction and per-round weight work.
