# qkv_proj_qknorm_rope — notes

**Approach.** `run` branches on shapes only.

- Prefill (tokens a multiple of 512): fused Pallas kernels. Grid = (8-head weight block [2560,1024],
  512-token block); the weight block stays in VMEM while x streams. Each step: one MXU matmul (bf16 in,
  f32 accumulate), round to bf16, per-head sum-of-squares/rsqrt in f32, round, norm weight in bf16, RoPE
  via one lane `roll` by 64 plus bf16 products and sum. No f32 intermediate reaches HBM. Every README
  rounding point is kept. V is a matmul+round kernel. cos/sin tables are built in XLA.
- Decode (64 tokens) and odd token counts: the baseline's XLA code verbatim (no way to measure a
  decode kernel here).

**Checked (CPU only).** `scan_solution` clean; `lower_check` null on all workloads; harness correctness
passes on all three workloads in interpret mode; at 1024 tokens the fused path is bit-identical to the
reference on >98% of elements.

**Not checked.** Nothing was compiled or timed on a TPU: VMEM use (~26 MB estimated, limit set to
48 MiB) and Mosaic support for each op are unverified.

**Expected.** Prefill: unmeasured estimate 1.5–3x (0.3–0.6 ms), from removing f32 HBM round trips and
elementwise passes. Decode: 1.0x (same program as the baseline).
