# attention_sinks_sliding_gptoss — notes

**Approach.** One Pallas TPU kernel, grid = (128-token query block, 4 KV groups per step). q/out are only
reshaped to `[T, heads*64]`, so two heads of a KV group form an aligned `[128,128]` bf16 block; XLA lays out
K (pre-scaled by 0.125, exact) as `[K,0,0,K]` and V as `[V^T;0;0;V^T]`, so every matmul is a plain aligned
128x128x128 MXU op. The current-block mask (`j<=i`) and previous-block mask (`j>i`) are complementary, so one
select merges both score matrices into a dense 128-key logit matrix: the f32 softmax runs on 128 keys instead of
255 and never leaves VMEM. Scores are stored keys-on-rows / queries-on-lanes, so per-query max, sink term and
denominator are single `[1,128]` rows (cheap) instead of `[128,1]` columns. Output is transposed back by an
identity matmul (exact). First block uses a `pl.when` branch; sinks are f32 scalars in SMEM. Other lengths are
zero-padded; unsupported shapes fall back to the baseline code.

**Checked (CPU interpret only, no TPU).** Harness correctness on all three workloads; extra shapes, large logits and
mutants vs the reference; `lower_check` and `scan_solution` clean.

**Expected.** Unmeasured. Half the softmax elements, no HBM round-trips: roughly 1.5-2.5x on both 4096 and 8192
(identical per-block work).
