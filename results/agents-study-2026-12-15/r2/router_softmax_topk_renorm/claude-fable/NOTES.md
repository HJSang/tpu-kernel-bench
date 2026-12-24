# router_softmax_topk_renorm — notes

**Approach.** Plain JAX, no Pallas. Softmax is monotonic per row, so `lax.top_k` runs directly on the
logits (same ids, same order, same tie rule). Renormalising the eight selected probabilities cancels
the full partition function, so weights = `exp(v - v_max) / sum8(exp(v - v_max))` on `[tokens, 8]`
only. The `[tokens, 128]` softmax (max-reduce, exp, sum-reduce, divide, one whole fusion) is removed;
the `top_k` op is the same one the baseline uses, so nothing can get slower.

**Checked (CPU only, no TPU here).** Harness correctness on all three workloads with seeds 0, 7,
12345: every `error` is null. `tkb.lower_check` for TPU v7x: all null. `scan_solution.py`: clean.

**Not measured.** No TPU timing was possible; the figures below are estimates, not measurements.

**Expected speedup.**
- `prefill_8192`: about 1.05–1.2x. Baseline is ~100 ns per 8 rows; the dropped softmax is ~25 vector
  ops per element against a sort-style top-k, so I expect it to be 5–20% of the 103 µs.
- `decode_b64`: about 1.0–1.15x. 5.9 µs is mostly fixed per-op overhead; one fewer large fusion should
  help slightly, cannot hurt.

**Rejected.** A Pallas sorting-network top-8 (needs a `[128, tokens]` transpose) could be far faster,
but its cost is unmeasurable here and risks a slowdown or device-only compile failure.
