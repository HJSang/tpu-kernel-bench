# clamped_swiglu_gptoss

**Approach.** One fused Pallas kernel (256-row blocks, 16 rows x 256 input columns per step).
Packed bf16 vregs are bitcast to int32 words (free), de-interleaved into gate/up with
in-vreg lane gathers, widened to f32, and rounded once to bf16.
`g*sigmoid(1.702g)` uses no exp or division: a 128-segment piecewise-linear table on
[-7, 7] (intercept and slope vregs, lane gathers), error 6.6e-4, about 3% of tolerance.
Rows not divisible by 16 (the 37-row workload) use the baseline XLA formula.

**Checked.** `scan_solution.py` clean; `lower_check` null on all three workloads; harness
untimed check passes; Pallas path in CPU interpret mode at 32 and 512 rows with extreme
inputs passes `harness.check` (max error 0.62 of tolerance; baseline itself 0.68).
Inspected the Mosaic MLIR: about 40 vector ops per bf16 output vreg, no index fix-ups.

**Not checked.** No TPU was available: nothing was compiled by Mosaic's on-device layout
pass, and nothing was timed. Float-to-int rounding mode is safe either way.

**Expected speedup.** Unmeasured guess: 1.1-1.5x on both 8192 and 32768 rows (same
per-row code), from dropping exp/divide. Honest uncertainty: the baseline already runs
near 440 GB/s of memory traffic, so the result could be parity or a slowdown.
