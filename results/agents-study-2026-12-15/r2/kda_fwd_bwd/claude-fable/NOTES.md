# kda_fwd_bwd — notes

**Approach (pure XLA, no Pallas, no while loops).** Each (batch, segment, head) is an independent
lane over the full time axis; tokens of other segments/padding become identity steps, so arbitrary
segment-id patterns work. Time is cut into 16-token chunks. Within a chunk the delta recurrence is
solved in closed form with small batched matmuls: cumulative log-decay is factored around the chunk
midpoint (|exponent| <= 40, no float32 overflow, no C×C×K tensor), and the unit-triangular system is
inverted exactly by nilpotent doubling. Every chunk yields an affine map `S' = Phi S + Psi` and
`out = OK S + OV`, all computed in parallel; only a 16-step chain of 64×64 matmuls is sequential
(unrolled). The VJP is autodiff of this graph, with hand-written VJPs for the chain and the inverse
(53 dots total).

**Checked (CPU only).** Harness correctness on all three workloads (errors null), `lower_check`
null, `scan_solution` clean. Extra: random interleaved segment ids, T not a multiple of 16,
saturated/zero decay. With every matmul operand rounded to bf16 (emulating the TPU default matmul
precision) the worst error is 0.17× the tolerance.

**Expected speed: not measured — no TPU here.** I expect roughly 1–2 ms versus 2.99 ms
(≈1.5–3×) on `public_training_smoke`, from op count (~50 small matmuls, ~180 fusions, no loop
overhead), but batched small-matmul cost on v7x is an estimate, not a measurement.
