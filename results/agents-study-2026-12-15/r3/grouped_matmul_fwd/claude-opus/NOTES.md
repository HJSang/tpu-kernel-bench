# grouped_matmul_fwd solution

**Approach.** One Pallas TPU kernel with MegaBlocks-style visit scheduling, but much larger tiles.
Shipped uses 128^3 tiles: hundreds of ~0.35 us grid steps, mostly overhead. Here each grid step is one (group, m-tile) visit
covering the full k and n (tm=256 when m>=1024, else 128). That is at most `m/tm + G - 1` steps
(11 to 23 here). Scalar-prefetched metadata drives the index maps. Visits go in m-tile order, so the f32 output block stays
in VMEM while consecutive groups write their own rows with a row-mask select. `rhs[g]` is fetched
once per group. bf16 MXU, f32 accumulation.

**Checked.** The CPU harness passes on all correctness workloads. Lowering for TPU7x gives no
errors on any shape. Extra interpret-mode tests on the tm=256 path (empty groups,
a single full group, 1-row groups, aligned groups) match float64 to within about 1e-5.
VMEM use is under 6 MiB.

**Expected.** Roughly bound by HBM traffic (rhs + lhs + out, 3 to 24 MB) plus about 20 steps of
overhead, so about 5 to 15 us against 89 to 248 us. That would be roughly 8 to 20x on each timed
workload. Not measured on a TPU.
