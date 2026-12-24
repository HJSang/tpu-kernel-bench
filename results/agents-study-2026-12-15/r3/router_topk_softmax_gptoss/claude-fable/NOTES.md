# router_topk_softmax_gptoss — notes

**Approach.** `run` branches on the token count.

- Decode (16..512 tokens, multiple of 16 → the b64 workload): one fused Pallas kernel. The MXU computes
  `w^T @ x^T` (bf16 in, f32 accumulate, transposed RHS), so logits arrive as `[32 experts, tokens]` with
  tokens on lanes. Bias add, bf16 round, top-4 as four rounds of sublane-axis max / index-min reductions,
  softmax over the four maxima, one `[8, tokens]` f32 store. XLA glue: one concat building
  `[w^T; bias rows]`, two slice+transpose+convert ops.
- Prefill (8192) and odd token counts: the baseline's XLA code, unchanged. Prefill is HBM-bandwidth bound
  (47 MB in 22.9 µs); without a device I could not argue a kernel win, so I kept it.

**Checked (CPU only, nothing timed).** Interpret mode vs. the float64 reference at 7, 16, 64, 128 tokens ×
4 seeds: all pass. `lower_check`, `scan_solution` and the harness untimed check are clean. Mosaic's
device-side layout passes do not run here, so on-device compilation of the kernel (unaligned K=2880,
64-lane arrays) is untested.

**Expected.** Decode: roughly 1.2–1.5x (about 4 ops instead of the baseline's 6–7, at ~4 µs of per-op
overhead) — an estimate, not a measurement. Prefill: 1.0x (baseline program).
