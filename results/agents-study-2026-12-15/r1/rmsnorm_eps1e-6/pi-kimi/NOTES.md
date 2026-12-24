## Approach

The 128-wide q/k normalization uses a fused Pallas TPU kernel over 64-row blocks. Each block is loaded once, converted to float32 for the sum of squares, normalized with `rsqrt(mean(x*x) + 1e-6)`, rounded to bf16, multiplied by the bf16 weight, and stored. The larger row block reduces tiny-row scheduling overhead and keeps values in VMEM between reduction and normalization. Other shapes retain the plain-JAX baseline because their measured bandwidth is already substantially better, avoiding regressions.

## Checks

- CPU correctness harness: all three untimed workloads passed, including both real Qwen3 fixtures.
- TPU v7x lowering: all eight workloads returned `error: null`.
- `scan_solution.py`: passed with no output.
- Maximum custom block is only 64x128, comfortably within VMEM even with pipelining.

## Expected timed speedups

No TPU was available, so these are estimates:

- `qwen3_4b_qk_norm_prefill_2048`: approximately **1.5–2x**. The baseline reaches only about 0.86 TB/s counting one input read and output write; fusing and processing 64 rows per program should improve reduction and launch efficiency.
- Decode, both wide prefills, and KV norm: **1.0x**, since the baseline path is deliberately retained.
