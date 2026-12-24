# rmsnorm_eps1e-6

**Approach.** Only `hidden == 128` (qwen3_4b_qk_norm_prefill_2048) takes a new path: a fused single-pass
Pallas kernel. Blocks are 8192 rows (8 grid steps, about 8 MiB of VMEM), processed in unrolled 64-row
chunks: bf16 to f32, square, lane sum, `*1/128 + eps`, rsqrt, multiply, round to bf16, bf16 multiply by
the weight (pre-broadcast to one 64x128 block). The row statistic stays lane-replicated, so x is read
once and nothing is compressed and re-broadcast. All other shapes run the baseline's exact XLA code.

**Checked (CPU only, no TPU available).**
- Harness untimed workloads pass; the 512x128 real-activation fixture goes through the kernel.
- Own interpret-mode runs at 65536x128 and other row counts (normal, outlier, tiny/zero rows) pass the
  harness check and match the bf16-rounded float64 reference bit for bit.
- `lower_check` and `scan_solution` are clean.
- Not verified: the on-device Mosaic compile, any timing.

**Expected speedup (estimates, unmeasured).**
- qk_norm_prefill_2048: roughly 1.2-2x. The baseline runs 2.2x slower per element here than on wide
  shapes; the kernel drops the second read of x and the per-row compress/broadcast. If the lane
  reduction itself dominates, the gain could vanish.
- decode_b64, prefill_8192, kv_a_norm, deepseek prefill: 1.0x (identical program to the baseline).
