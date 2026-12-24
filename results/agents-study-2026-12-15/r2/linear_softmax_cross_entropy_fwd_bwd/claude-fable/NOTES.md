# linear_softmax_cross_entropy_fwd_bwd — notes

**Approach (pure XLA, no Pallas).** Baseline times scale with B·V (8x between
workloads), not with matmul MACs (16x), so it is bound by passes over the
[B,V] tensor. `solution.py` writes the VJP by hand with the fewest passes:
bf16 `x @ w` with f32 accumulation → row max → one f32 `exp` pass → row sum →
`g = bf16(e/s − onehot)` (rounded once, 2 B/elt) → `dx = g @ wᵀ`, `dw = xᵀ @ g`
(bf16 operands, f32 accumulation). No log-prob tensor, no [B,V] scatter, no
f32 copies of x/w, gradient matmuls read half the bytes.

**Checked (CPU only, no TPU here).** Harness correctness on all five
workloads: pass. `lower_check`: all null. `scan_solution`: clean.
Saturated case over 3000 extra seeds: 0 failures (worst 13 out-of-tolerance
`dw` elements, 13.1 allowed; mean 2.8). That thin margin is inherent to a
bf16 `g` operand. An earlier variant storing `exp` as bf16 (double rounding)
failed 5/8000 input sets, so I dropped it for ~10% more traffic.

**Expected speedup: unmeasured.** Estimate from counting [B,V] passes
(~7.5 f32-equivalents vs ~11–12 for the baseline): roughly 1.3–1.6x on both
`tokamax_small` and `public_medium_smoke`. Not validated on device; a fused
Pallas kernel might be faster but I could not verify VMEM or timing here.
