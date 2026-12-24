# router_topk_softmax_gptoss — notes

**Approach.** Pure JAX/XLA, branching on the token count. No TPU was available, so nothing here is measured.

- GEMM (f32 accumulation), bias, bf16 rounding and `lax.top_k` are the baseline's, unchanged, at every size.
- `tokens <= 1024` (decode, odd_tokens): the softmax over the four selected logits is rewritten as
  `w_j = 1 / sum_i exp(t_i - t_j)` — one broadcast-exp-reduce instead of max-reduce, exp, sum-reduce,
  divide. Sum >= 1, so the output is always finite; overflow gives the correct limit 0.
- `tokens > 1024` (prefill): exactly the baseline program. It is bound by reading 47 MB of `x` from HBM
  (~17 of 22.9 µs); I had no verifiable way to beat it, and 16 exps/row would cost more than it saves.

**Checked (CPU only).** Harness correctness on all three workloads, seeds 0/7/11/12345: all `error: null`.
`lower_check` for TPU7x: all null. `scan_solution.py`: clean. Prefill StableHLO is byte-identical to the
baseline's. CPU-optimized HLO (a proxy, not the TPU compiler) shows decode softmax going from 5 fusions to 1.

**Expected speedup (unmeasured estimates).**
- decode_b64: ~1.1–1.4x, assuming the 4.1 µs is mostly per-op overhead of ~6–7 device ops and 2–3 are removed.
- prefill_8192: 1.00x (same program).
