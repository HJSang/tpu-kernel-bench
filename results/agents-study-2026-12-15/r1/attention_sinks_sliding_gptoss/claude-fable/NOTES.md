# attention_sinks_sliding_gptoss

**Approach.** One Pallas kernel, grid over 128-token blocks, in-kernel `fori_loop` over KV heads.
- Sliding-window merge: a query block's band is the lower triangle vs the current key block plus the
  strict upper triangle vs the previous one. The two 128x128 score blocks are merged with one select into
  a fully valid 128-key matrix, so softmax work (round, max, exp, sum, cast) is half the baseline's
  masked 255-key window. No 8x K/V repeat; everything stays in VMEM.
- Queries in lanes (8 heads x 128 tokens = 1024 lanes), keys in rows: reductions run over sublanes and
  max/denominator/sink are 1-row vectors.
- Only plain and rhs-transposed bf16 matmuls (f32 accumulation); V^T and the output are transposed
  exactly through identity matmuls.
- Scores rounded to bf16, softmax in f32 with the sink in max and denominator only, probs rounded to bf16.
  K is pre-scaled by 1/8 (exact).
- Tokens not a multiple of 128 are zero-padded.

**Checked.** CPU interpret mode: harness small workload passes; extra multi-KV-head and batch>1 cases
match the reference (max error 0.11 of tolerance, same as baseline). `lower_check` clean for all three
workloads; `scan_solution` clean.

**Not checked.** Nothing ran on a TPU: Mosaic compile, VMEM (estimated a few MiB) and speed are unverified.

**Expectation.** If the baseline is elementwise-bound, roughly 1.5-2x on both timed workloads
(~0.35 ms and ~0.7 ms); this is an estimate, not a measurement.
