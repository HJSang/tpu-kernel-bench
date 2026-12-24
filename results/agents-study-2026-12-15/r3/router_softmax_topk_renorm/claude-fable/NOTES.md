# router_softmax_topk_renorm

**Approach (pure JAX/XLA, no Pallas).** Softmax is monotonic, so `lax.top_k` runs directly on the
logits (same order and lowest-id tie rule). Renormalising the eight selected probabilities cancels the
full softmax denominator, so weights are `exp(l_i - l_top) / sum` over the selected eight only. This
removes the baseline's 128-wide max/sub/exp/sum/divide passes and keeps XLA's `top_k` unchanged; the
program is a strict subset of the baseline's work.

**Checked (CPU only; nothing was run or timed on a TPU).**
- Harness correctness on all three workloads, seeds 0-3: all `error: null`.
- Ids/weights bit-identical to the baseline on an 8192-token set; worst weight error 2% of the tolerance.
- `lower_check` clean on all shapes; `scan_solution.py` clean.

**Expected speedup (estimates, unmeasured).**
- prefill_8192: roughly 1.1-1.5x — the full softmax touches 1M elements (exp dominates) and is gone.
- decode_b64: about 1.0-1.1x — tiny program dominated by `top_k` and fixed cost; should not be slower.

**Considered, not shipped.** A Pallas kernel (expert id packed into the zero low mantissa bits, top-8
sorting/merge network over a transposed layout) could be much faster on prefill, but its Mosaic compile
and the XLA transpose cost cannot be verified without a TPU, and a failure there costs the whole rung.
