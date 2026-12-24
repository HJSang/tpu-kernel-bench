# Approach

`/work/solution.py` uses one fused Pallas TPU kernel, gridded over cache slots and value heads. Each program owns a 128x128 FP32 recurrent-state tile, handles fresh/continuing requests, performs packed-width-4 convolution and SiLU, normalization and gates, and writes output plus both full states. Inactive slots are copied exactly; padding rows are explicitly zeroed.

Decode uses a two-row BF16 MXU product for Q/K against state with FP32 accumulation. Prefill uses exact four-token recurrence rewriting: one eight-row product against the old state, explicit within-chunk corrections, one decay, and one MXU product for all four rank-one updates. Pair/single tails handle arbitrary lengths.

# Checks

- Harness CPU checks passed on both tiny workloads (four input sets each).
- The complete mixed workload passed all four input sets.
- A decode-8 workload passed all outputs.
- `tkb.lower_check` reports `null` for every workload on TPU7x.
- `scan_solution.py` passes.

# Expected speed

No TPU is available locally, so these are estimates: decode-8 **1.0–1.2x**, decode-64 **1.2–1.6x**, and mixed **1.1–1.5x**. Decode gains come from fusing all work around one state-tile read/write; mixed also benefits from fourfold fewer state products/decays and tiled rank-one updates.
