# rope_yarn_interleaved_deepseek

**Approach.** Prefill (tokens >= 512, multiple of 64): one fused Pallas pass over `q_pe` viewed as
`[tokens*128, 64]`. The MXU de-interleaves with two constant 0/1 bf16 permutation matmuls
(`x@P1 = [a|b]`, `x@P2 = [b|a]`, exact, 8 tokens per matmul); the VPU computes
`[a|b]*[cos|cos] + [b|a]*[-sin|sin]` in f32 and rounds to bf16 once. No strided slices, concatenation
or intermediate HBM arrays. cos/sin and `k_pe` use the baseline's XLA code. Decode (64 tokens) and
the 37-token workload run the baseline path unchanged.

**Checked (CPU only, no TPU here).** Full harness `--no-time` on all three workloads (kernel in
interpret mode, 4 input sets): all `error: null`. `lower_check`: all null. `scan_solution`: clean.

**Not verifiable here.** Mosaic's own compile (bf16 matmul with K=64, row broadcast) and all timings.

**Expected.**
- `deepseek_v3_prefill_8192`: estimate 2-4x faster (baseline 1.454 ms looks like several materialised
  HBM passes; this is one read + one write, ~140 vector ops/token). Unmeasured guess.
- `deepseek_v3_decode_b64_long_context`: same program as the baseline, so ~1.0x (kept deliberately:
  a 10 µs workload where kernel fixed costs could lose).
