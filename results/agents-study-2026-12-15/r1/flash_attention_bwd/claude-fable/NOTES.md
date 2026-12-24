# flash_attention_bwd — notes

Nothing was run on a TPU; the speedups below are estimates, not measurements.

## Approach
`run` picks a path from static shapes only.

- **seq < 4096** (b4_s1024, b1_s2048, small workloads): the baseline's `jax.vjp` code verbatim. The
  lowered StableHLO is byte-identical to `baseline.py`, so it should tie. I could not measure a
  change there, so I did not risk one.
- **seq >= 4096** (b1_s4096): analytic VJP in plain JAX/XLA (no Pallas), per block of 1024 query
  rows. Rows `[r0, r0+1024)` only see keys `[0, r0+1024)`, so each block's strips are cropped: 10/16
  of the seq×seq elements are materialised, in arrays no larger than the s2048 workload's. Matmuls
  take bf16 operands with float32 accumulation; softmax, `P*(A-D)` and the dk/dv sums are float32.

## Checked (CPU only)
- Harness correctness passes on all five workloads, including b1_s4096.
- b1_s4096 on two more seeds: no element outside tolerance, worst error 0.6× the limit.
- `lower_check` all null; `scan_solution.py` clean.

## Expected
- b4_s1024, b1_s2048: 1.00x (same program; only run-to-run noise).
- b1_s4096: about 1.6x from the element count alone (~1.7 ms vs 2.74 ms), up to ~3x if per-element
  cost falls to the baseline's s2048 rate (9.5 vs 20 ps/element).
