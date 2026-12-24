# qwen3_4b_layer_decode — notes

**Approach.** Norms, projections, RoPE, `wo` and the MLP are the baseline's XLA code. Cache attention is
one Pallas kernel, grid (batch, 1024-position blocks), K/V streamed once in native row layout
(`[capacity*8, 128]`, a reshape only). Block indices are clamped via scalar-prefetched `seq_lens`, so blocks
past the visible prefix should never be fetched; an inner loop with a dynamic trip count skips masked
128-position chunks. Per chunk: `q[32,128] @ K^T` on the MXU, fold the four 8-head groups into one
half-live `[8, rows]` array, bf16 score/scale rounding, online softmax (shared running reference max),
unfold, bf16 `p @ V`. The new token is merged in XLA. No concat or transpose of the caches.

**Deviation.** Weights are rounded to bf16 before normalisation (online softmax), not after as in the
reference.

**Checked (CPU only, nothing timed on a TPU).** Harness small workload passes; `lower_check` clean for
all three; scanner clean. Batch 4/capacity 2048 with lengths 0/100/1500/2048: error ratios match the
baseline (max 0.51 vs 0.62).

**Expected, unmeasured.** Baseline times fit ~3 passes over both caches; mine reads ~58–62% once.
If bandwidth-bound: b8 ~1.5–2×, b64 ~2–3×. Risks: kernel vector work (~50 ops per 16 positions) dominating,
XLA copying on the reshape, or unchanged blocks being refetched; any could erase the gain.
