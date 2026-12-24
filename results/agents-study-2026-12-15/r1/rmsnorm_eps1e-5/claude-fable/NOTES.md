# rmsnorm_eps1e-5 — notes

**Approach.** Branch on shape.
- Small inputs (decode 64x4096, odd_rows): the baseline's exact XLA program; 3 µs is launch
  overhead, nothing to win.
- Large inputs (prefill 8192x4096): one-pass Pallas kernel. XLA reads `x` from HBM twice (reduce
  fusion, scale fusion) and writes once; the kernel reads each 512-row block (4 MiB,
  double-buffered, 16 grid steps, ~16 MiB VMEM) once. Inside, a `fori_loop` over 64-row steps:
  phase 1 = f32 sum of squares per 16-row strip, lane-reduce, `rsqrt(mean+eps)`; phase 2 =
  `bf16(x_f32*scale) * w` with a bf16 multiply. Rounding points match the contract.

**Checked (CPU only).** Harness passes all three workloads in interpret mode (prefill output
bit-identical to the reference on my test shapes); `lower_check` and `scan_solution` clean.
NOT verified: Mosaic compilation on a real TPU, and every timing.

**Expected.** decode: 1.00x (same program). prefill: the baseline's 64.65 µs matches 3 HBM
passes at ~3 TB/s, so it looks memory-bound; two passes would be ~45–50 µs, about 1.3–1.4x,
provided in-kernel compute keeps up with the DMAs. This is an unmeasured estimate: if the
vector unit is the bottleneck the gain shrinks toward 1.0x, and Pallas per-step overhead could
make it a loss.
