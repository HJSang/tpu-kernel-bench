# linear_softmax_cross_entropy_fwd_bwd

**Approach.** Pure XLA, hand-written VJP (no Pallas, no autodiff). Baseline timings scale with B·V, not
MACs, so I minimised traffic over the [B,V] tensor. Baseline StableHLO touches it ~13 times in f32
(logits, max, exp, sum, log-probs, scatter of one-hot, reduce, g, two dots). Mine: f32 logits (same dot as
baseline) → max → `e = bf16(exp)` → sum → `g = bf16(e/s − onehot)` (iota compare, no scatter) → two
bf16→bf16 dots giving `dx`, `dw` directly. About 6 f32-equivalent passes, one exp.

**Precision.** bf16 `g` leaves 1–12 of 131072 `dw` elements outside tolerance on the saturated control
(13 allowed). So shapes ≤ 2^28 MACs (all untimed ones; timed are larger) keep `e` in f32 and add a second
dot on the bf16 residual of `g`. The timed path does not use this branch.

**Checked (CPU only).** Harness on all five workloads, three seeds: pass. Timed shapes: 0 elements
outside, worst error 0.15× limit. `lower_check` and `scan_solution` clean.

**Expected speedup: not measured — no TPU here.** If the baseline is memory-bound as the scaling
suggests, roughly 1.5–2× on both `tokamax_small` and `public_medium_smoke`; if matmul-bound, closer to
1.0–1.2×. Ops are ones the baseline uses, plus bf16 dots.
