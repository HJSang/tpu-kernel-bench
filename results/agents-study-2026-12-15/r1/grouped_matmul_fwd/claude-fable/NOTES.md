# grouped_matmul_fwd — notes

**Approach.** One Pallas kernel, grid = one step per group. `lhs` and `out` are full-array blocks
(Pallas lowers them as `synchronous`: moved once, single-buffered); only `rhs[g]` (k×n) is fetched
per step, prefetched during the previous group. In a step, each 128-row lhs tile that intersects the
group's rows does one MXU matmul against the whole `rhs[g]` (bf16 operands, f32 accumulation) and is
stored under a row mask (same select idiom as the shipped kernel). Offsets come from the
scalar-prefetched `group_sizes` in-kernel, so there are no XLA metadata ops. Irregular k/n are
zero-padded to 128 in XLA (untimed workload only).

**Checked (CPU only, nothing run on a TPU).** Harness correctness on all seven workloads in interpret
mode (two seeds), `lower_check` clean at every shape, `scan_solution` clean. VMEM ≤ ~10 MiB
(limit set to 48 MiB). Unverified: Mosaic compile and timing on real hardware.

**Expected speedup (estimate, not measured).** Fitting the shipped times gives ≈27 µs fixed metadata
+ 0.185 µs per 128³ step + 0.3 µs per output tile; it runs 240–992 steps. Mine runs 8–16 steps with
the same matmul volume and 7–24 MiB of HBM traffic (≈3–9 µs). I expect roughly 2–5× on all four
timed workloads, largest on `m2048_k1024_n512_g16`; lower bound depends on how fast Mosaic runs
128×k×n matmuls.
