# router_topk_softmax_gptoss

**Approach.** Shape-dispatched.
- Decode (tokens % 16 == 0 and <= 512, i.e. b64): one fused Pallas kernel, no grid. `x @ w` on the MXU
  (bf16 in, f32 accumulate), bias, bf16 rounding, top-4 as four max/mask rounds across the 32 expert
  lanes (lowest index wins ties, like `top_k`), softmax of the four, both outputs written directly.
  It replaces XLA's dot / fusion / TopK / softmax chain, whose per-op overhead dominates at 4 µs.
- Prefill 8192 and odd token counts: the baseline's XLA code unchanged (HLO verified identical). The
  prefill is bound by reading 47 MB of `x`; I saw no safe win there.

**Checked (CPU only, no TPU here).** Scan clean; `lower_check` null on all three workloads; harness
`--no-time` passes all three (decode through the kernel in interpret mode); kernel output bit-identical
to the baseline on 48 input sets at 16/64/128/512 tokens.

**Not checked.** Nothing was timed, and Mosaic's layout passes run only in libtpu, so the kernel's
on-device compile is unverified. It uses only mainstream ops (matmul, lane max/sum reductions,
compare/select, iota, exp, casts), but K=2880 and N=32 are not 128-aligned in the matmul.

**Expected.** Decode b64: roughly 1.5-2x faster (estimate, one op instead of ~five). Prefill: 1.0x.
