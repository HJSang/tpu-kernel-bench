# rmsnorm_fwd_bwd — notes

**Approach.** One fused Pallas kernel: grid over 512-row blocks, each DMA'd HBM→VMEM once; y, dx and
dweight all come from that copy (2 array reads + 2 writes, versus the baseline's several fusions that
each re-read x/dy). Inside a block a `fori_loop` walks 16-row chunks × 128-lane tiles, so every value
is 1–2 vregs: pass 1 = float32 `sum(x²)` and `sum(dy·w·x)` per row; pass 2 = `y = bf16(w·bf16(x·r))`,
`dx`, and `dy·n` added to a (16, hidden) f32 VMEM accumulator, row-reduced at the last grid step.
Statistics are f32; HF rounding points kept. ~21 MB VMEM. Row counts not divisible by 16 (the 37-row
workload) use the baseline's plain-JAX path.

**Checked (CPU only).** `scan_solution` clean; `lower_check` null on all workloads; harness `odd_rows`
passes; kernel in interpret mode vs the float64 reference at 96 rows and at full 8192×2560 with
512-row blocks (worst error ≈0.26× tolerance, like the baseline). Not verified: Mosaic's layout pass
and VMEM (libtpu only), and all timings.

**Expected speedup (unmeasured).** Baseline moves ~8–10 array-passes of HBM traffic; this moves 4. If
memory-bound: ~1.5–2× on both workloads (≈0.06–0.08 ms, ≈0.24–0.31 ms). If vector-compute-bound, less:
~1.2–1.4×.
