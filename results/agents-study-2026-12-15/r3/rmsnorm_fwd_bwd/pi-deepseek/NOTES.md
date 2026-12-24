# rmsnorm_fwd_bwd — fused single-pass Pallas TPU kernel

**Approach.** `/work/solution.py` is one Pallas TPU kernel with `grid=(ceil(rows/64),)`: each program
loads a [64, 2560] block of `x` and `dy` (double-buffered window, `pl.Buffered(2)`), computes the row
stats in float32, writes `y = bf16(weight * bf16(x*r))` and `dx = r*g - normed*(r²T/H)` (bf16), and
writes one partial `sum_rows(dy*normed)` row into a `(nblocks,1,hidden)` float32 scratch (the extra
size-1 axis is what makes a one-row TPU block legal). A tiny `jnp.sum` over that scratch finishes
`dweight`. So the whole op moves the minimum traffic: read `x`+`dy` once, write `y`+`dx` once, weight
read once per program (0.4%), 5 MB of partials for 32768 rows.

Algebraic re-use keeps the vector-op count near-minimal: one `dy*w` product, `g*x` for the row term,
one shared `normed`, fma-shaped `dx`, and `y` computed with a single bf16 multiply after the bf16 cast
of `normed` (reproduces the HF/reference rounding exactly).

**Checked.** `scan_solution.py` clean; TPU v7x lowering is `null` for all three workloads; harness
correctness on the odd-row workload passes; an extra CPU interpret-mode sweep over rows =
37/64/128/200/512 against the float64 reference has no errors, worst error ≈0.19–0.31× tolerance
(the same bf16-output-rounding floor as the calibration), `y`/`dweight` essentially exact.

**Expected speed.** Baseline 0.1227 / 0.4601 ms; this reads 0.17/0.67 GB (≈0.06/0.24 ms at 2.8 TB/s)
in one kernel instead of the baseline's multi-kernel f32 materialisations, so I expect ≈1.4–1.8×
faster on both timed workloads, limited by vector throughput rather than HBM.
