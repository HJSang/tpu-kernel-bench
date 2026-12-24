# rmsnorm_fwd_bwd

**Approach:** One fused Pallas kernel does the forward pass and the VJP in one HBM pass. It reads x
and dy once and writes y and dx once. Row blocks are 512 (16 / 64 grid steps); double-buffered, they
use about 21 MB of VMEM, and the limit is 48 MB. An inner fori_loop works on 16-row chunks with f32
statistics. dweight partials collect in an (8, 2560) f32 VMEM scratch across the sequential grid and
are reduced at the last step. Small or odd row counts use one full block (≤256 rows) or zero
padding, which adds nothing to dweight.

**Checked:** CPU interpret mode passes odd_rows, and my own 512- and 600-row tests stay within 0.25×
of the tolerance. TPU7x lower_check is clean and the scan passes. Nothing was timed: no TPU here.

**Expected:** The minimum traffic is 4 × rows × 2560 × 2 B: about 60 µs at 8192 rows and 240 µs at
32768 rows, at 2.8 TB/s. The baseline takes 123 µs and 460 µs, which looks like about two XLA passes.
I expect about 1.6–1.9× on both workloads if the VPU work (~18 ops/element) stays under the DMA time.
