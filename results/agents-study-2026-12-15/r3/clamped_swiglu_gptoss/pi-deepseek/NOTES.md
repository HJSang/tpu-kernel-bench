# clamped_swiglu_gptoss

## Approach
The reference rounds every intermediate to bf16, so the plain-JAX baseline's HLO contains a
f32<->bf16 convert pair around every arithmetic op: ~25 elementwise vector ops per output
element (fused into one loop with two `slice{::2}` reads and one contiguous store). The
`rtol=atol=0.02` contract does not need those intermediate roundings, so `/work/solution.py`
evaluates the whole expression in float32 with one rounding at the end:

    g = min(gate, 7); u = clamp(up,-7,7)+1
    out = (u*g) * (0.5 + 0.5*tanh(0.851*g))       # sigmoid via tanh, no f64, no bf16 math

Loads/stores are exactly the baseline's (two strided slices + contiguous store), so the
speedup comes from 12 vector ops instead of 25 — the sigmoid also avoids the f32 divide,
which TPUs emulate. No Pallas/DMA gamble: the memory path is the baseline's, so nothing can
regress.

## Checked
- `scan_solution.py`: clean.
- `lower_check` for TPU7x: no errors on all three workloads; HLO = 12 elementwise ops
  (baseline 25).
- Harness check (reference vs output, exact tolerance/fraction rule) on 8192, 2048, 512, 37
  rows, seeds 1-2 and extreme/uniform +/-40 inputs: 0 elements outside tolerance, worst
  error 0.62x of the limit (baseline calibration was 0.72x), no NaN.

## Expected speed
~2x on both timed workloads (25 -> 12 vector ops per element); memory-bound floor would
make it ~1.0x, still not slower than the baseline.
