# ragged_gather_reduce — notes

**Approach.** `solution.py` is a self-contained port of the upstream Tokamax SparseCore
kernel (same partitioning, metadata compaction, indirect gather, generic scatter-add path),
with one change: blocks where every token has exactly two valid routes (compacted pair k
belongs to token k; checked in the wrapper) store `w0*x0 + w1*x1` with a plain vector store
to a known accumulator row instead of an indexed scatter-add, and skip clearing the
accumulator. Other blocks take upstream's generic path unchanged.

**Checked.**
- `scan_solution.py`: clean. `lower_check`: all five workloads lower for TPU7x.
- CPU harness check passes, but off-TPU `run` uses a plain-JAX fallback, so that does
  **not** exercise the kernel.
- The SparseCore kernel itself was **never executed**: interpret mode crashed inside
  `emit_pipeline` (`'Fake' object has no attribute 'arg_names'`). I only validated the
  wrapper metadata plus a NumPy emulation of both kernel paths against the reference
  (10 cases, incl. 128-valid-but-not-pairs blocks). Mosaic compilation and VMEM fit on the
  device are unverified (scratch sizes equal upstream's).

**Expected (estimates, nothing timed).**
- `public_two_route_8192`: faster, maybe 1.2–1.5x, if the kernel is compute-bound
  (scatter-adds dominate); ~1.0x if gather-bound.
- `public_generic_7168`, `qwen3_5_397b_tp8_prefill_8192`: ~1.0x (same code path as shipped).
