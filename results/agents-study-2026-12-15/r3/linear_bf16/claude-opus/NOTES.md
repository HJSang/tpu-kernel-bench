# linear_bf16 solution notes

**Approach.** Roofline check per timed workload (v7x TC ~1150 bf16 TFLOP/s, ~3.2 TB/s HBM read):
- QKV prefill, Gemma down, DeepSeek q_b: compute-bound, XLA already at ~77-80% of MXU peak.
- LM head decode: XLA streams the 778 MB weight at ~3.2 TB/s, which is about the HBM limit.
- o_proj decode (64x4096x4096): XLA reads the 33.5 MB weight at only ~2.2 TB/s, so there is room.

Without a TPU to measure on, every Pallas kernel risks a slowdown that would cost R2. So only o_proj
gets a Pallas kernel: x (512 KB) stays in VMEM, w is streamed in (4096, 256) column blocks (2 MB,
double-buffered DMA, 16 steps), and each step writes its own output block (no accumulator, no K loop).
All other shapes, including the odd correctness shape, use the baseline `jnp.dot` path unchanged.

**Checked.** scan_solution passes. lower_check: every workload lowers for TPU7x. The CPU harness passes
odd_projection. An interpret-mode run of the Pallas path at the o_proj shape matches float64 within
bf16 rounding (max abs err 0.015 on values up to 5). VMEM use is ~5 MB.

**Expected.** o_proj: ~11.5-13 us vs 15.4 us (~1.2-1.3x), because it is near HBM-bound with only a ~0.7 us
prologue exposed. Other workloads: 1.0x (same XLA program as the baseline).
