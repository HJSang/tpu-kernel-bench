# grouped_matmul_fwd — notes

**Approach.** One Pallas kernel, grid = `m/128 + num_groups - 1` visits. The row axis is cut at every
m-tile start and every group start; each segment is one visit that loads one `(128, k)` lhs tile and
that group's whole `(k, n)` rhs, does a single bf16→f32 MXU matmul over full k and n, and stores only
the segment's rows (masked select, like the shipped kernel). Versus shipped `(128,128,128)` tiling:
16–32× fewer grid steps, no accumulator read-modify-write per k tile, each rhs read from HBM once.
Visit metadata is a few fused compare/reduce ops (no sort, repeat, histogram or roll). Irregular k/n
are zero-padded to multiples of 128 (untimed workload only).

**Checked (CPU only, no TPU available).** Harness check passes on the three small workloads;
`lower_check` is clean for all seven; `scan_solution` is clean. Interpret-mode runs match the
reference on all four timed shapes and on extra cases (empty/aligned/single groups); metadata
verified on 1400 random group-size sets.

**Not measured:** any TPU timing, Mosaic compilation, VMEM (budget ≈ 4 MiB).

**Expected speedup (estimate, not a measurement).** Same matmul work as shipped but far less per-step
and XLA-metadata overhead: roughly 2–5× on all four timed workloads, largest on
`m2048_k1024_n512_g16` (992 → 31 steps).
