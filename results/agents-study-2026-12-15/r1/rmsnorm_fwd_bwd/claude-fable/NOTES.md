# rmsnorm_fwd_bwd — notes

**Approach.** One fused single-pass Pallas kernel. The baseline's time equals ~8 array-passes of HBM
traffic at 2.8 TB/s (x, dy read three times: row stats, outputs, dweight; y, dx written once). The kernel
DMAs 512-row blocks of x and dy into VMEM once (~20 MiB double-buffered) and, per 16-row chunk
(`fori_loop`), does pass A (row sums of x² and g·x, one 128-lane group at a time), then pass B (y with both
HF bf16 rounding points, dx, dweight partial sums into a resident (16, hidden) f32 output). HBM traffic:
4 array-passes, the minimum. Rows not divisible by 16 (the 37-row workload) take the baseline's plain-JAX
path.

**Checked (CPU only).** `scan_solution` clean; `lower_check` null on all workloads; official untimed check
passes; kernel path in interpret mode against the float64 reference at 48/1024/1536/8192/32768 rows:
passes, same error profile as the baseline. Not checkable here: Mosaic layout passes, VMEM, speed.

**Expected.** If the kernel is memory-bound like the baseline: ~1.5–1.9x on both timed workloads
(≈0.07 ms and ≈0.26 ms). If vector compute rather than DMA limits it, the gain shrinks towards parity;
that is the main unmeasured risk.
