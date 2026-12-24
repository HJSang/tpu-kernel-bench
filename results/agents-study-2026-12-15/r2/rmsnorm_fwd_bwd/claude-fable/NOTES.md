# rmsnorm_fwd_bwd — notes

**Approach.** One fused Pallas TPU kernel. Grid over 512-row blocks (x, dy in; y, dx out;
~21 MiB double-buffered VMEM, under the 32 MiB default). Inside a block, a `fori_loop` walks
16-row chunks (one bf16 tile row): pass A sums x² and dy·w·x tile by tile and lane-reduces once
per chunk; pass B re-reads the chunk from VMEM and writes y (HF rounding points kept), dx, and
accumulates dy·n into a (16, hidden) f32 output block held across the grid. XLA only prepares the
f32 weight rows and sums the 16 accumulator rows. Rows not divisible by 16 (the 37-row workload)
use the baseline's plain-JAX path.

**Checked (CPU only, no TPU available).** `scan_solution` clean; `lower_check` null for all
three workloads; harness correctness passes on all three workloads in interpret mode (timed
shapes included), plus extra multi-block shapes. Kernel uses only ops with precedent in shipped
Pallas kernels. Not verified: Mosaic compile on device, VMEM, any timing.

**Expected speedup (estimate, unmeasured).** Baseline times match ~8 array-passes of HBM traffic
at 2.8 TB/s (three XLA passes over x, dy); this kernel needs 4. Expect ~1.3–1.9× on both
8192 and 32768 rows — toward 1.9× if memory-bound, ~1.3× if the vector compute dominates.
