# RMSNorm fwd+bwd on TPU v7x — one pass over HBM

**Design.** `/work/solution.py` is one `pl.pallas_call` (grid=(1,)) whose body
is a `pltpu.emit_pipeline` over row blocks of 64 x 2560. Per block it loads
`x` and `dy` once (bf16), recomputes `rstd = rsqrt(mean(x^2)+1e-6)`, writes
`y` and `dx` (bf16) and accumulates `dy*normed` into a `[64, 2560]` float32
VMEM accumulator, reduced to `[2560]` once at the end (no per-block
cross-lane reduce). `weight` is a trivial-window VMEM block spec.

**Why faster.** HBM traffic is the minimum `4*rows*2560*2 B` (671 MB at 32768
rows) = ~0.24 ms at the measured 2.8 TB/s copy rate, while the plain-JAX
baseline runs at ~1.46 TB/s (0.46 ms), leaving about half the bandwidth
unused. Elementwise work is also minimal (~16 f32 vector ops/element vs ~17
plus a cross-lane axis-0 reduce): each row reduction is one multiply + one
add pass, and `rstd^3*dot/hidden` is per row.

**Config.** 4-deep buffering on all four streams (~1.9 MB in flight); VMEM
footprint ~10 MiB of 32 MiB.

**Checks.** `scan_solution.py` clean; `tkb.lower_check` clean for all three
workloads; verified against `reference.py` at 37/8192/32768 rows: worst error
0.34x/0.26x/0.0036x of tolerance, 0 bad elements. 37 rows uses plain JAX
(rows % 64 != 0).
