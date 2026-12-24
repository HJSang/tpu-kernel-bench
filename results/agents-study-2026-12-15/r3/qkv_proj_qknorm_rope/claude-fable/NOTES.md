# qkv_proj_qknorm_rope — notes

**Approach.** Shape-dispatched.

- Prefill (tokens ≥ 1024, multiple of 512): Q and K run in one fused Pallas kernel. Grid = (1024-column
  weight block, 512-token block); the weight block stays resident in VMEM. Each step: MXU matmul (bf16 in,
  f32 acc), then per head, in 32-row chunks: round to bf16, lane-sum of squares, rsqrt, norm weight, RoPE
  (`pltpu.roll` by 64, sign folded into the sin table), one bf16 write. All contract rounding points are
  kept. V has nothing to fuse and uses XLA's dot.
- Decode (64) and odd sizes: the baseline XLA path, unchanged.

**Checked (CPU only).** Harness correctness on all three workloads in interpret mode: pass (~99.97% of
elements bit-equal to the reference). `lower_check` and `scan_solution` clean.

**Not checked.** Anything on a TPU: Mosaic compile (native bf16 multiply/add, lane roll), VMEM (estimated
~21 MiB plus temporaries; limit set to 48 MiB), and all timings.

**Expected.** Decode: 1.0x (same program). Prefill: unmeasured. I expect roughly 1.2–1.8x, because the
baseline takes ~4x the MXU-peak time for these matmuls and fusion removes its HBM passes over Q/K. It
could be slower if Mosaic's matmul trails XLA's.
