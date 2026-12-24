# sparse_mla_fwd: notes

**Approach.** One grid-less TensorCore Pallas kernel, no gather. The packed cache sits in VMEM.
Per sequence, pages are dequantized lazily in 128-position chunks (8 pages, page table in SMEM),
only up to the largest index a token selects. Each token attends densely over those chunks;
top-k selection becomes a multiplicity mask built by a one-hot x one-hot MXU matmul (`-1` matches
nothing). Both attention matmuls are bf16 with f32 accumulation. Other layouts fall back to the
baseline's XLA code.

**Checked (CPU only).** Harness passes all five workloads in interpret mode, including the timed
shapes; worst error is 0.29 of tolerance on fresh seeds. `lower_check` and `scan_solution` clean.
**Not verified:** nothing ran on a TPU. `lower_check` skips Mosaic's layout passes, so device
compilation is untested.

**Expected speed (unmeasured guess).** It drops the SparseCore gather, page-id kernel and most
XLA glue. Decode does ~1.2x the shipped attention work (58 vs 48 chunks); mixed dequantizes 36
chunks instead of 240. Guess: decode 1.1-1.5x, mixed 1.5-2.5x; decode could come out slower.

**Caveat.** Unselected rows of a selected chunk are read and multiplied by zero, so non-finite
bytes there would propagate (the generator never produces them).
