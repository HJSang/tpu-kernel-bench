# attention_sinks_sliding_gptoss — notes

**Approach.** One Pallas TPU kernel, grid over 128-token query blocks, q/out in native `[T, 64, 64]`
layout (no XLA transposes of the big arrays). Per KV head, the 8 query heads are folded to a
`(1024, 64)` matrix (same pattern as JAX's ragged-paged-attention kernel) and multiplied against
the previous and current 128-key blocks. Their valid regions are complementary (prev: key > token,
cur: key <= token), so one select merges them into a fully valid `(1024, 128)` score matrix:
exp/softmax work is halved versus the baseline's 255 keys + sink. Logits are shifted by the per-head
sink instead of the row max, so the sink adds exactly 1 to the denominator (no row-max pass, no
second exp). Scores and probabilities are still rounded to bf16; softmax is f32. All intermediates
stay in VMEM; `0.125` is folded into K (exact).

**Caveat.** The sink shift is exact while `logit - sink < 85`; beyond that it saturates (finite).

**Checked (CPU only).** Harness correctness workload passes; extra interpret-mode runs (384 tokens,
16/2 heads; batch 2) match the reference with the same error as the baseline (0.08x tolerance).
`lower_check` passes for all three workloads; `scan_solution` is clean.

**Not measured:** no TPU here, so speed and VMEM fit (limit raised to 56 MiB) are unverified.
Expectation, from reasoning only: 2x or better on both timed workloads (half the vector work, no
HBM round trips for intermediates).
