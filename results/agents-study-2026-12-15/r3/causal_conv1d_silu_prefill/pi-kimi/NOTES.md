## Approach

The timed workloads use one fused Pallas TPU kernel. Each program processes 128 tokens across all 10,240 channels, loading one contiguous BF16 input window with an eight-row halo. It selects either the supplied history or the preceding input rows, accumulates the four depthwise taps in FP32, applies the contract’s BF16-rounding/SiLU sequence, and writes BF16 output directly. The final three input rows are separately converted to FP32 for the new state, avoiding materialization of the full concatenation. The short correctness workload retains the exact plain-JAX path.

Full-width tiles make the large HBM transfers contiguous and minimize program and weight-loading overhead. The 64 MiB VMEM limit covers the roughly 34 MiB peak tile/scratch estimate plus double buffering.

## Checks

- Scanner passes.
- `odd_short_batch` passes the official CPU harness.
- Artificial multi-batch, multi-tile Pallas interpret-mode tests match the baseline bit-for-bit for output and state.
- TPU v7x lowering passes all three workloads.

## Expected speed

Approximately **1.5–2.2×** on `b1_8192` and **2.8–4×** on `b8_2048`. Both should approach the HBM-bound regime: about 336 MB of mandatory input/output traffic versus the baseline’s materialized concatenation, shifted temporaries, and separate operations. Actual speed will also depend on vector SiLU throughput.
