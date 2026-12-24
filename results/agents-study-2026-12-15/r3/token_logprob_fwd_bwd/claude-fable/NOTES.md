# token_logprob_fwd_bwd — notes

## Approach
Pure XLA with a hand-derived VJP (no Pallas, no `jax.vjp`):
1. `row_max = max(x)` — one read of logits.
2. `row_sum = sum(exp(x - row_max))` — one read.
3. `dlogits = where(col == t, g, 0) - (g/row_sum) * exp(x - row_max)` — one read, one write,
   one elementwise fusion (iota compare instead of a dense scatter).
4. `logprob = (x[t] - row_max) - log(row_sum)` — M-element gather.

An `optimization_barrier` on the per-row operands stops CSE sharing the M×V `exp` between
passes 2 and 3.

The baseline also zero-fills an M×V buffer, scatters into it, reduces it, re-reads it, and
materialises `exp`: roughly 9–10 M×V HBM passes versus 4 here.

## Checked (CPU only; no TPU, nothing timed)
- Harness untimed workloads pass; `lower_check` clean on all five; `scan_solution` clean.
- All five shapes (m256 as m32) vs the float64 reference, several seeds, plus target == argmax:
  worst 0.01× (logprob) and 0.12× (dlogits) of tolerance, same as the baseline.
- CPU-optimised HLO: three M×V fusions.

## Expected speedup (unmeasured estimate)
~1.5–2.3× on all three timed workloads, from fewer HBM passes. Chosen over a Pallas kernel
because Mosaic compilation cannot be verified here.
