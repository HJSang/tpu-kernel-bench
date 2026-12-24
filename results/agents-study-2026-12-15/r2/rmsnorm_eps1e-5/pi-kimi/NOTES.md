## Approach

For aligned shapes, `solution.py` uses one fused Pallas TPU kernel with 64 rows per program (128 programs for prefill, one for decode). Each program loads its bf16 input tile once, computes sum-of-squares and RMS in float32, rounds the normalized values to bf16, and applies the bf16 weight. The tile remains on-chip between reduction and normalization, avoiding any second HBM read. Other aligned row counts use 8-row blocks so tails are handled; the irregular correctness workload retains the plain-JAX baseline.

The 64-row kernel needs roughly 8 MiB or less including temporaries and double buffering, below the 32 MiB scoped-VMEM limit.

## Checks

- The supplied CPU correctness check passes `odd_rows`.
- Tiny aligned Pallas tests, including non-64 row counts, agree with the baseline (only occasional one-bf16-ulp reduction-order differences).
- TPU v7x lowering reports `null` errors for every workload.
- `scan_solution.py` passes.

## Expected speed

- **Decode:** about **1.05–1.2x**, from a single fused program and minimal HBM traffic; absolute gain is limited by kernel overhead.
- **Prefill:** about **1.15–1.3x**, primarily from avoiding a possible second input read. Minimum input/output traffic is 128 MiB, with a roughly 48 μs bandwidth floor versus the 64.65 μs baseline.
