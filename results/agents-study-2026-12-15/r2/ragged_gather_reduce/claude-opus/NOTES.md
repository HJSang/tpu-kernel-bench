**Approach.** One Pallas kernel with a grid over token blocks. `x` stays in HBM and is viewed as uint32
(`ref.bitcast`): word (s,h) holds rows 2s (low half) and 2s+1 (high half), so each row DMA is 32-bit and one
sublane wide. The scalar core starts one DMA per *valid* route (masked routes are skipped) into a
double-buffered VMEM slab; the next block is issued before waiting. Waits are batched 8 rows at a time.
The VPU picks the half with `(w << sh) & 0xFFFF0000` (an exact bf16 to f32 conversion), multiplies by the masked
f32 weight and accumulates in f32. Slabs are zeroed once (no NaN in skipped slots). Shapes the kernel
can't handle (the odd-row control) use the XLA baseline.

**Checked.** CPU interpret on the untimed workloads and scaled-down timed patterns (multi-block),
all inside tolerance. `lower_check` passes for all 5 workloads and
the scan is clean.

**Expected.** HBM traffic is about 60 µs, 52 µs and 0.36 ms at 2.8 TB/s, against baselines of 0.29, 0.35 and
2.04 ms. The likely limit is how fast DMAs can be issued (16k, 4k and 57k). I expect roughly 2–4x on each
workload. Not measured on a TPU.
