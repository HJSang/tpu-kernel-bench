# rmsnorm_one_plus_w_gemma3 — notes

**Approach.** `run` branches on shape only.

- `prefill_8192` (8192x5376): single-pass Pallas kernel, 256-row blocks (32 grid steps, ~12 MiB
  VMEM). Each 16-row strip is processed tile by tile: float32 sum of squares (4 accumulators), one
  lane reduce + rsqrt, then `x * scale * (1+w)` in float32, one bf16 rounding, store. Strips are
  software-pipelined. `1+w` is a small float32 `[16, hidden]` XLA input, fetched once.
- `decode_b64`, `qk_norm`: the baseline's exact XLA program (fixed costs / lane reduction dominate;
  no evidence a kernel would win).

**Checked (CPU only, no TPU).** Harness `odd_rows` passes; `lower_check` null for all four
workloads; kernel in interpret mode at 3328x5376 (same blocks) is within tolerance and matches XLA
except 4e-6 of elements; scan clean. Kernel MLIR uses only
load/extf/mulf/addf/multi_reduction/rsqrt/truncf/store.

**Expected speedup — estimates, not measurements.**

- prefill_8192: baseline moves 3x88 MB through HBM in 85.7 µs, about the stated bandwidth; the
  kernel moves 2x88 MB. Expect ~1.1–1.35x if memory-bound as it appears; parity or slightly slower
  if the baseline is compute-bound. Mosaic compile on device is untested.
- decode_b64, qk_norm: 1.0x (identical program).
