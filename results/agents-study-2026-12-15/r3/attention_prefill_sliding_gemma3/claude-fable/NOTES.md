# attention_prefill_sliding_gemma3

**Approach.** Plain JAX/XLA (no Pallas), banded instead of dense. Queries are cut into blocks of
256 rows; block `n` scores only the key slab `[n*256-1024, n*256+256)` (1280 keys) instead of all
`tokens` keys. K/V are front-padded by 1024 and the slabs built with slices plus one concat. The two Q
heads of each KV head are stacked as rows of one batched matmul, so K/V are never repeated. The
rounding chain is the baseline's (f32 QK, bf16, scale, bf16, bf16-min mask, f32 softmax, bf16, PV,
bf16); the scale multiply is done in f32. The mask is iota-based.

**Checked (CPU only).** Harness correctness on all four workloads, including both timed shapes;
extra shapes (batch 2, odd token counts, group 1/3/4) against the reference; `lower_check` and
`scan_solution` clean.

**Expected speedup (not measured on a TPU).** The baseline looks HBM-bound on its `tokens^2`
score tensors (time scales about 4x from 4096 to 8192). Score elements per query drop from `tokens`
to 1280: 3.2x fewer at 4096, 6.4x at 8192. After slab-building overhead I expect roughly 2.5-3x at
4096 (about 0.7-0.8 ms) and 4.5-6x at 8192 (about 1.3-1.6 ms).
