# clamped_swiglu_gptoss — notes

**Approach.** Plain XLA, one fused pass, same memory path as the baseline (two stride-2 slices, all bf16).
Only the logistic is replaced: `sigmoid(x) = p / (p + n)` with `p ≈ 2^t`, `n ≈ 2^-t`, `t = x·log2(e)/2`,
both built from bf16 bit patterns (`q = int16(gate·157)`, bitcast `(127<<7) ± q`). Their piecewise-linear
errors nearly cancel in the ratio (~1% in the exponent). Versus the baseline, `logistic` becomes convert +
two int16 adds + one bf16 add + one divide; gate is also clamped at −96 so finite inputs stay finite.

**Why not Pallas.** A TensorCore kernel cannot deinterleave along lanes, and XLA expands a bf16→u32 bitcast
into the same strided slices, so a kernel would add a pass.

**Checked (CPU only, nothing run on a TPU).** Harness correctness on all three workloads (seeds 0 and 12345),
`lower_check`, `scan_solution`. All finite bf16 gates × 17 up values: worst error 0.72× tolerance (baseline
0.68×), none outside.

**Expected speed.** Unmeasured; the same ratio on both workloads. If the TPU's logistic is a software exp
(my assumption), roughly 1.2–1.5×. If it is a cheap native instruction, this could be slightly slower than
the baseline.
