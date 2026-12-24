# grouped_matmul_fwd solution

**Approach.** One Pallas TPU kernel. A tiny XLA prologue lists one grid step per (non-empty group,
m-tile) intersection, in row order: at most m/tm + G - 1 steps (tm = 256, or 128).
Padding steps repeat the last block indices, so there is no DMA, and their compute is skipped. Each
step multiplies the whole lhs tile [tm, k] by the whole rhs[g] [k, n].
So each rhs is DMA'd once and each lhs tile once. The f32 output tile stays in VMEM across visits;
each step writes rows `>= group start`, and later groups overwrite rows past the group's end.

**Checked.** CPU interpret harness, TPU7x lowering at every shape and the scan all pass. Extra edge cases match the reference (max err ~1e-5): empty leading, middle and trailing
groups, a single group, size-1 groups, n=130, and the m1024 timed shape.

**Expected speedup.** The shipped kernel spends its time on overhead from about 100-250 tiny 128³
grid steps. Mine runs 15-23 steps and moves close to the minimum HBM bytes (4-24 MB, ~3-9 µs). I
expect about 10-25 µs per workload, roughly 5-15x faster on all four timed workloads. Not measured on a TPU.
