# rmsnorm_eps1e-6

**Approach.** A Pallas kernel tiled over rows. Each block is `tm` full rows, about 2 MiB of bf16, with at least 4 grid steps. The sum of squares skips XLU cross-lane reductions. The kernel adds the 128-lane chunks of `x*x` in f32 on the VPU. One MXU matmul with `ones(128,128)` then sums the lanes and broadcasts each row's sum to every lane. The squares are split into bf16 hi and lo parts with f32 accumulation, about 2^-16 relative error. Output: `bf16(x*rsqrt)` times the weight, rounded to bf16. Shapes with rows < 128 (decode, odd_rows) keep the XLA baseline because they are overhead-bound.

**Checked.** The CPU harness passes. Interpret-mode tests at hidden 128, 512, 2560 and 7168, with 800x outliers, found 0 elements out of tolerance. lower_check and the scan are clean.

**Expected, from the 2.8 TB/s roofline. Not run on a TPU.**
- prefill_8192: about 1.3x (ideal 30 µs vs 43.4 µs).
- qk_norm: 2x or more (ideal 12 µs vs 38.8 µs). The MXU lane sum avoids the XLU bottleneck.
- kv_a: about 1.4x.
- deepseek_7168: about 1.3x.
- decode: same as the baseline.
