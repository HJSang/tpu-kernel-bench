## Approach

For `gemma3_27b_decode_b64`, `run` uses a fused Pallas TPU kernel over eight row blocks. Separate gate/up block specs read the two halves without a materialized split, and each block writes bf16 output directly. GELU is evaluated in fp32. A saturated, numerically optimized [3/2] rational approximation replaces `tanh`, reducing vector special-function work; activation and final multiplication still round to bf16 as required.

The irregular seven-token workload and 4096-token prefill retain the baseline JAX/XLA path. In particular, prefill is already close to measured HBM copy bandwidth, so changing it adds regression risk with little possible gain.

## Checks

- `scan_solution.py`: passed.
- CPU harness, correctness-only workload: passed.
- TPU v7x lowering at all three workload shapes: all errors `null`.
- Four full random decode inputs checked against the float64 reference: zero elements outside tolerance, all finite.
- Additional 20-million-element approximation test: failure fraction about `1e-7`, well below the allowed `1e-4`; no outlier-limit issue.
- Scoped VMEM is only a few MiB, below 32 MiB.

## Expected speed

Decode: approximately **1.1–1.4x**, from lower tanh cost and a single fused memory pipeline; actual speed remains bounded by HBM and fixed kernel overhead. Prefill: **1.0x** (unchanged baseline path).
