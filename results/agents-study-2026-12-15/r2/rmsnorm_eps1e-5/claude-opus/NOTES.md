# rmsnorm_eps1e-5

**Approach.** For the large-row case (prefill 8192x4096), a Pallas TPU kernel streams 256-row
blocks (2 MiB bf16 in, 2 MiB out, double-buffered: ~8 MiB VMEM) over a 32-step grid. Inside each
block, a fori_loop works through 16-row chunks: sum of squares in f32, rsqrt, round to bf16, then
multiply by the weight in f32 and round once more. A bf16*bf16 product is exact in f32, so this
matches the baseline's bf16 multiply bit for bit. Small shapes (decode b64, odd_rows) keep the
plain XLA baseline path, since decode is dominated by launch overhead (1 MiB of traffic).

**Checked.** CPU harness (odd_rows) passes; lower_check for TPU7x passes on all workloads; the Pallas
path in interpret mode on 2048x512 and 2048x4096 is bit-identical to the baseline (max error vs the
float64 reference 0.016). Solution scan passes.

**Expected.** Prefill moves 128 MiB. The baseline (0.0647 ms) runs at ~2.07 TB/s; a pipelined Pallas
stream should get ~2.4-2.6 TB/s, i.e. ~0.050-0.055 ms (~1.15-1.3x). Decode: same as the baseline
(same XLA program), ~1.0x.
