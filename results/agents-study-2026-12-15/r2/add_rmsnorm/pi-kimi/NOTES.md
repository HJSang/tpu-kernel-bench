## Approach

For `hidden=4096` and row counts divisible by eight, `solution.py` uses one fused Pallas TPU kernel. Each program handles an `(8, 4096)` tile: it adds and rounds the residual to bf16, writes `h`, computes the float32 row-wise mean square and reciprocal square root, rounds the normalized values to bf16, then applies the bf16 weight. Eight-row tiles align with TPU vector tiles, expose pipelining across programs, and keep VMEM use far below 32 MiB. Other shapes use the plain JAX baseline expression, preserving irregular-shape correctness.

## Validation

- Passed `validation/scan_solution.py`.
- Passed the supplied CPU correctness check for `odd_rows`.
- Passed additional four-input-set numerical checks of the fused path at `(8, 4096)` and `(64, 4096)`.
- Passed `tkb.lower_check` for TPU v7x on every workload; all errors were `null`.

## Expected performance

Decode should improve by roughly **1.2–1.7x** because the small workload benefits from direct fused tiling and reduced fixed overhead. Prefill should be approximately **1.0–1.15x**: it is HBM-bound, with about 268 MiB of unavoidable input/output traffic, giving a roughly 0.096 ms roofline versus the 0.114 ms baseline. These are estimates; no TPU is available locally.
