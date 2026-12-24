# rmsnorm_one_plus_w_qwen35 — Pallas TPU kernel

**Approach.** A single Pallas kernel tiled over rows. The full 5120-wide row is in each block,. x is read from HBM once and out is written once. The (1,5120) weight block stays in VMEM. Each grid step writes (1+w) in f32, broadcast to the chunk height, into a VMEM scratch. A fori_loop then works through 16-row chunks: x is cast to f32, sum of squares, rsqrt(mean+eps), times x, times (1+w), then one bf16 cast.
Tiling: prefill 8192 uses 256-row blocks (32 steps, about 10.5 MB double-buffered). Decode 64 uses 2×32-row blocks so the second input DMA overlaps with compute. 37 rows: one block.

**Checked.** CPU interpret correctness passed on all 3 workloads. TPU v7x lowering passed with no errors on all 3. The scan_solution check passed. I had no TPU, so nothing was timed.

**Expected.** Prefill moves 168 MB. The baseline's 82 µs is about 2.0 TB/s. A pipelined kernel should get close to the copy bandwidth (2.8 TB/s, about 60–65 µs), so roughly 1.2–1.3×. Decode is dominated by launch and DMA latency (1.3 MB). Expect about parity to slightly faster, maybe 1.0–1.3×; this is uncertain.
