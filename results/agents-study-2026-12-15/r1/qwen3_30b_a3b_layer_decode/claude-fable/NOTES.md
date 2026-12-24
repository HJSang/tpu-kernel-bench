# qwen3_30b_a3b_layer_decode — notes

**Approach.** Projections, norms, RoPE, router and top-8 stay in XLA (baseline's rounding points). Two Pallas kernels replace the slow parts:

- **Attention** (grid = batch): one whole cache row of K and V (`[capacity, 512]` bf16) per step. Per KV head: `q @ K^T`, bf16 score rounding, mask from `seq_lens` (scalar prefetch; POISON never contributes), f32 softmax, bf16 probs `@ V`. The new token's score enters as lane 0 of a side array; its V term is added in XLA. No cache concat or transposes.
- **MoE** (grid = min(8·batch, 128) slots): a scalar-prefetched ascending list of *used* expert ids drives the index maps, so only routed experts' weights are streamed. Each step runs all tokens densely (routing weight 0 if not selected), bf16 accumulation in ascending expert order.

**Checked (CPU only).** `scan_solution` clean; `lower_check` null on all workloads; harness `odd_batch` passes; extra interpret-mode runs (batch 8/cap 256, batch 20/cap 128) against the reference: worst error 0.39× tolerance, no worse than the baseline.

**Not run on a TPU.** Expected, unmeasured: b8 ≈ 0.4–0.8 ms (vs 3.45), b64 ≈ 1–3 ms (vs 8.63): the baseline's 128-iteration loop, per-pair weight slices and cache copies disappear.
