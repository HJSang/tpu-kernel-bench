# grouped_matmul_fwd — notes

## Approach
One Pallas kernel, MegaBlocks-style, but each grid step multiplies a whole `[128, k]` lhs tile by one
group's whole `[k, n]` rhs (block index from scalar-prefetched metadata), then row-masks into the out
tile. Steps = `m/128 + G - 1` (15 or 31) instead of shipped's 240–992 steps of 128³. Same m tile as
shipped, so MXU work is never more than the baseline's.

Metadata (segment bounds, group id, tile id per step) is a rank-based merge of tile starts and group
starts: a few fused compare/sum ops, no sort, gather, scatter or while (83 StableHLO ops vs 301).

Shapes with `k` or `n` not a multiple of 128 (one untimed workload) take the plain-JAX baseline path.

## Checked (CPU only — nothing was run on a TPU)
- Harness correctness: all 7 workloads pass in interpret mode.
- `lower_check`: all 7 lower for TPU7x; `scan_solution` clean.
- Metadata against numpy on 400 random group layouts (empty, aligned, trailing-empty groups).
- Kernel's Mosaic op set is a subset of the shipped kernel's.

## Expected speedup (estimate, unmeasured)
Baseline times fit ≈ 26 µs fixed + 0.26 µs/step. With 15–31 larger steps and lighter metadata I expect
roughly 10–30 µs per call: about 3–8× on all four timed workloads. Peak VMEM ≈ 3 MiB.
