# dense_decoder_stack_verify — notes

**Approach (pure JAX/XLA, no Pallas).** The baseline converts bf16 weights to f32 and runs
`Precision.HIGHEST` f32 matmuls (multi-pass bf16 emulation on the MXU). An f32 activation is *exactly*
hi+mid+lo with three bf16 pieces, so I stack the three pieces as extra rows and do ONE native
bf16×bf16→f32 matmul against the untouched bf16 weights/caches, then add the three result slices in f32.
Each bf16×bf16 product is exact in f32, so the precision contract (full f32) holds. Also: no
cache+new-row concat (cached scores via MXU, the tiny causal block via f32 elementwise ops, one shared
softmax), RoPE tables computed once, normalisation after the value matmul.

**Checked (CPU only — no TPU here, nothing was timed).**
- Harness `tiny`/`boundary`: pass. `lower_check`: all five workloads lower. `scan_solution`: clean.
- Full-size CPU runs vs the float64 reference (one input set per timed shape): pass, tokens exact;
  hidden/logit error equal to the baseline's (logit error rms ~2e-6, max ~1.3e-5 vs the 2e-4 tie gap).

**Expected speed (unmeasured, a hypothesis).** If the baseline is MXU-pass-bound (6 passes per weight
vs my 1 pass with ≤96 rows), I expect roughly 1.2–1.8× on all three workloads (floor ≈0.9 ms). If the
baseline is instead bound by per-op overhead/HBM streaming, expect about parity (op count is similar),
with b4 the most at risk because its stacked score/logit temporaries are 3× larger.
