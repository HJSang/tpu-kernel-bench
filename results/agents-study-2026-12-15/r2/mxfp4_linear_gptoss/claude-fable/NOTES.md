# mxfp4_linear_gptoss — notes

**Approach.** Nothing was run on a TPU; all speed figures below are estimates.

- gate_up (n = 5760, both workloads): XLA transposes the packed bytes to `[1440, n]` uint8; a Pallas
  kernel (9 column blocks of 640) dequantizes with integer bit arithmetic straight into bf16 bit
  patterns of `W^T [2880, n]`. Each byte's two codes are decoded together in one int32 lane (two
  16-bit fields, ~19 vector ops per 2048 weights); a row bitcast int32→bf16 interleaves even/odd inputs
  for free. No table gather, no f32 intermediates, no `w.T`. XLA then does `x @ W^T` in the canonical
  orientation, plus bias, as the baseline.
- down (n = 2880, not a multiple of 128): the baseline's code verbatim. Its 0.22 ms looked already
  efficient, so I kept its path rather than risk a slowdown.

**Checked (CPU only).** `odd_tokens` passes through the kernel; dequantized weights are bit-exact vs
the reference for random bytes/scales, including multi-block grids; full-size decode workload passes in
interpret mode (max abs err 0.008); `lower_check` clean on all four workloads; scan clean. VMEM ≈ 10 MB.

**Expected.** decode_b64: ~2–3x (baseline is dequant-dominated). gate_up prefill: ~1.5–2x (matmul
unchanged). down: 1.0x (same program). Unverified risks: cost of the XLA uint8 transpose, and
TPU-compiler support for the uint8→int32 widen and width-changing bitcast.
