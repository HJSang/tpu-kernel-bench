# router_softmax_topk_renorm

## Approach
Plain JAX/XLA, no Pallas. Softmax is strictly monotone per row, so `lax.top_k` runs on the raw
logits (same ids, same lowest-id tie rule), and the full-softmax denominator cancels in the
renormalisation: `w = exp(v - v[:, :1]) / sum(exp(v - v[:, :1]))` over the eight selected logits only.
This removes the baseline's three 128-wide passes (row max, exp+sum, exp/divide); the `top_k` op and
the 8-wide sum/divide/cast are unchanged, so the HLO is a strict subset of the baseline's work.

## Checked (CPU only — nothing was run or timed on a TPU)
- Harness correctness on all three workloads, seeds 0–3: every `error` null.
- `lower_check` for TPU7x: all null. `scan_solution.py`: clean.
- Compared lowered StableHLO with the baseline's to confirm fewer ops.

## Expected speedup (estimates, unmeasured)
- prefill_8192: saves two `exp` passes and a max pass over 1M elements. Gain depends on how much
  of the 0.103 ms is `top_k`; I guess 10–40%.
- decode_b64: overhead-dominated at 6 µs; roughly half the fused kernels remain, so I guess 10–40%,
  but it could be near noise.

I did not attempt a Pallas top-k kernel: without a TPU I could not show it beats XLA's `top_k`, and
a slower kernel would lose R2.
