## Approach

`solution.py` uses one fused Pallas TPU kernel for the non-tiny shapes. Each program loads a large row tile, converts it to float32, computes the row mean square and `rsqrt`, rounds the normalized tile to bf16, applies the bf16 weight, and stores the output. The input tile stays in VMEM, avoiding a second HBM read between reduction and normalization. Static tiles are at most 262,144 elements (2,048 rows maximum), leaving generous VMEM headroom for float32 temporaries and double buffering. The 64-row decode retains the baseline JAX path because fixed overhead dominates there. Out-of-bounds Pallas masking handles odd rows.

## Checks

- `scan_solution.py`: passed.
- CPU harness, all three correctness-only workloads: all errors `null`, including both real-activation fixtures.
- `lower_check` for TPU7x: all eight workloads lowered with `null` errors.
- No TPU was available, so speedups below are estimates, not measurements.

## Expected timed speedups

- `qwen3_4b_decode_b64`: **1.00x** (same baseline path).
- `qwen3_4b_prefill_8192`: **1.3–1.5x**, primarily from eliminating the second input read.
- `qwen3_4b_qk_norm_prefill_2048`: **1.5–2.2x**, from that saving plus fewer program/reduction overheads.
- `deepseek_v3_kv_a_norm_prefill_4096`: **1.1–1.4x**, with fixed overhead limiting gains.
- `deepseek_v3_prefill_4096`: **1.3–1.5x**, primarily from reduced HBM traffic.
