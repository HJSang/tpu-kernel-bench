# router_sigmoid_grouped_topk — notes

**Approach.** For tokens >= 1024 (prefill): XLA transposes logits to `[blocks, 256 experts, 8, 128]`, so
each (8,128) vector register holds one expert for 1024 tokens. One Pallas kernel (grid = 8 blocks) does
the whole router with elementwise float32 register ops only: sigmoid, bias add, exact running top-2 per
group, group rank by pairwise compares, then 8 rounds of "max → first equal expert → record id and
unbiased score → knock out", and the normalisation. No sort/top_k/gather/scatter, no reductions or
cross-lane/sublane ops (only basic Mosaic ops, since nothing could be compiled on a TPU here).
VMEM ≈ 5 MiB.

For tokens < 1024 (decode b64, odd_tokens): the baseline's XLA path, unchanged; the fixed 1024-token
block would not clearly beat 45 µs.

**Checked (CPU only).** Harness check on odd_tokens; kernel in interpret mode at 37 and 8192 tokens
against the reference (ids equal baseline, weights within 1.2e-7); exact-tie / saturated / ±inf logits
give finite, baseline-identical ids; `lower_check` and `scan_solution` clean.

**Expected (not measured on TPU).**
- prefill_8192: ~280K vector instructions plus one 8 MB transpose; estimate 0.2–0.5 ms vs 5.09 ms
  (10–25×).
- decode_b64: same program as baseline, ~1.0×.
