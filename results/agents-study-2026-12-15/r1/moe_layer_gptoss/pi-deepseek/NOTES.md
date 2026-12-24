# gpt-oss routed MoE — approach

**Decode (T=64) / correctness tokens: unchanged dense per-expert loop.** Every
expert is used, so all 1.6 GB of weights must be streamed; the baseline already
runs at 2.2 TB/s of the 2.8 TB/s peak, and the route counts (max 33) make any
grouped kernel pad M by >12x. `_dense` is the baseline math verbatim → ~1.00x
(R2 safe).

**Prefill (T=4096): grouped GEMM.** The 4·T route rows are stably argsorted by
expert, `x` rows gathered into that order, and two megablox `gmm` (fp32
accumulate and fp32 out, so the bf16 bias add precedes the single rounding)
compute only the 16384 selected (token, expert) pairs — 6.5 TFLOP → ~0.9 TFLOP.
Tiling (tm, tk, tn) = (256, 256, 512), picked from measured route counts
(M padding 1.47x, weight re-reads 3.1 GB). Contributions are un-permuted,
reshaped to (T,4,2880) and summed in fp32.

**Checked:** scan passes; TPU-v7x lowering null on all 3 workloads; `gmm` exact
(1e-7) vs per-group matmul at this tiling, incl. empty/unaligned groups; full
grouped and dense pipelines vs the float64 oracle, 4 seeds each: ≤4e-5 of
elements outside tolerance (limit 1e-2), no 10x outliers, all finite.

**Expected:** prefill ~3–4 ms → ~3.5–4.5x; decode ~1.0x.
