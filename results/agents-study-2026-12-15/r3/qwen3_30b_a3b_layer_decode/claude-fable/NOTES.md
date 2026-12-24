# qwen3_30b_a3b_layer_decode — notes

**Approach** (`/work/solution.py`): norms, projections, RoPE, router/top-k stay in XLA (baseline code).
Two Pallas kernels replace the heavy parts:

1. **Cache attention** — grid over requests; K/V read in place as `[C,512]` blocks (no concat/transpose
   of the caches). Per KV head: `q[8,128] · K[C,128]ᵀ` → lane-major `[8,C]` scores, mask by `seq_len`
   (scalar prefetch), f32 softmax including the new token's score, bf16 probs `@ V`. Same rounding points
   as the baseline.
2. **MoE** — data-dependent weight streaming: XLA builds the ascending list of *used* experts; the
   block index maps read it via scalar prefetch, so each used expert's weights are fetched once and
   applied to the whole batch (unrouted tokens get weight 0, an exact no-op). bf16 accumulation in
   ascending expert order is preserved. Padded slots repeat the last id and skip compute.

**Checked (CPU only, nothing run on a TPU):** harness `odd_batch` passes; `lower_check` clean for all
three workloads; import scan clean; interpret-mode comparison against the float64 reference at
b8/cap256 and b64/cap128 (both expert-slot paths) — error ratios at or below the baseline's.

**Expected speedup — unmeasured estimates:** the baseline runs 64/512 sequential mat-vecs with 9 MB
weight slices plus a 128-iteration `nonzero` loop. I expect roughly 2–4x on both timed workloads
(b8: ~52 expert fetches instead of 64 loop iterations plus loop overhead; b64: 128 fetches instead of
512). Main unknowns: Mosaic matmul cost per expert step and VMEM/compile behaviour on the real device.
