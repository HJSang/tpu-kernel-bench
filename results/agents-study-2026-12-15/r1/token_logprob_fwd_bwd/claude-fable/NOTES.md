# token_logprob_fwd_bwd — notes

**Approach.** One fused Pallas kernel, grid over 8-row blocks with the *full vocabulary* in VMEM
(`(8, V)` in, `(8, V)` out, double-buffered: 19.5 MB for V=151936, 31.8 MB for V=248320, limit raised
to ~38 MiB there). Logits are read from HBM once and dlogits written once. In VMEM, per block:
1. lane-wise running max (8 vreg accumulators carried through a loop), one lane reduction;
2. `e = exp(x - max)` stored to the output buffer, lane-wise sums (4 accumulators);
3. in-place scale by `-g / sum`;
4. per row: `+g` at the target tile and a masked gather of the target logit (token ids via scalar
   prefetch), giving `logprob = x[t] - (max + log(sum))`.

Shapes with `V % 128 != 0` or `M % 8 != 0` (the two correctness workloads) use an analytic plain-XLA path.

**Checked (CPU only).** Harness untimed workloads pass; `lower_check` null on all five; scan clean.
Pallas path in interpret mode against the float64 reference at (16, 151936), (8, 248320, scale 20) and
small shapes with repeated/edge targets: errors ≤ 0.01× tolerance.

**Not checked.** Nothing ran on a TPU: Mosaic compilation, VMEM fit and all timings are unverified.

**Expected speedup (estimate, unmeasured).** Baseline needs roughly 5 HBM passes; this needs 2 and one
`exp` per element. If HBM-bound: ~1.5–2.5× on all three workloads; if compute-bound, near parity or modestly faster.
