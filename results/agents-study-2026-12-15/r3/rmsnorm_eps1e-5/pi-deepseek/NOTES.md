# rmsnorm_eps1e-5 — notes

**Approach.** One Pallas TPU kernel for large row counts: grid over bands of 128 whole rows
(1 MiB of bf16). Each band: load once, upcast to fp32, `sum(x*x)` per row, `rsqrt(ss/h + 1e-5)`,
round that row scale to bf16, fold it into the bf16 weight, multiply the bf16 band, store.
All three windows are double-buffered, so loads/stores overlap the arithmetic. The weight's
index map is deliberately non-constant so the lowering does not treat it as a "trivial window"
and serialize its 8 KB load in front of each band. Small shapes (decode 64x4096, odd rows) use
the baseline verbatim: launch-bound, nothing to gain and R2 margin to lose.

**Why faster (prefill 8192x4096).** The baseline is two kernels: a reduction pass plus an
apply pass that re-reads x -> 192 MiB of HBM. This reads x once -> 128 MiB, and ~5 vector ops
per element vs ~7-8 for the two baseline passes. Expect ~1.3-1.5x; R3 comes from this shape.

**Checked.** `scan_solution.py` pass; `lower_check` clean on all three shapes (Mosaic dump
confirms double buffering, ~4 MiB windows); CPU interpret numerics vs a float64/HF-rounding
oracle: 0 violations, worst element 0.61x of tolerance, exact on decode/odd rows.
