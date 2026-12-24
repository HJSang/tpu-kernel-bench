## Approach

Self-contained Tokamax SparseCore kernel (no runtime Tokamax dependency), retaining FP32 accumulation and BF16 output. Relative to the shipped baseline, it uses the newer upstream algorithm: dense blocks reduce routes in registers instead of scatter-adds; generic and fixed-pair loops process 64 columns per iteration; full generic chunks omit masks; adjacent pairs are summed before scattering; output tiles stay natively BF16; and route metadata uses one stable co-sort. All-invalid blocks take a direct zero-output path. The default shape-derived column partitioning is unchanged to avoid regressions. CPU execution uses plain XLA solely for local checking.

## Checks

- `scan_solution.py`: passed.
- CPU harness on both correctness-only workloads: all errors `null`.
- TPU7x lowering on every workload, including all three timed shapes: all errors `null`.
- Compared old/new compacted source indices, destinations, weights, and route counts over 16 cases covering groups 2/4/8/10, all-valid, all-invalid, random, and paired routes: passed.

## Expected speed

- `public_two_route_8192`: roughly 1.3–1.8x; its all-valid blocks avoid accumulator clearing and scatter-adds.
- `public_generic_7168`: roughly 1.1–1.4x from pair reduction, unrolling, native output tiles, and cheaper metadata.
- `qwen3_5_397b_tp8_prefill_8192`: roughly 1.05–1.25x from unrolled unmasked generic chunks and metadata/output improvements. Actual TPU timing was unavailable.
