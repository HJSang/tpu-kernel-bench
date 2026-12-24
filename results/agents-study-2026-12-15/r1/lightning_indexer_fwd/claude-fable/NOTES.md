# lightning_indexer_fwd — notes

**Approach** (`/work/solution.py`; fast path when head_dim=128, page_size=128, heads%16==0, else the baseline's XLA code — the two tiny workloads use that):
1. XLA: one u8 gather puts key bytes in logical page order; scales via the baseline's E8M0 convert.
2. One Pallas kernel, grid over sequences:
   - FP8 E4M3→bf16 with packed 16-bit SWAR int32 ops (two keys per lane, ~17 ops per 4096 elements), subnormals exact via `min(n, 2n-2^-6)` in bf16. Keys land as [even | odd].
   - per token: one bf16 MXU matmul (64×128 · 4096×128ᵀ, f32 accumulate), relu·w, sum over heads, scale, causal mask; rows blended into dense (8, 4096) score tiles.
   - last step: 16× argmax top-k for all tokens.
3. XLA epilogue: un-permute, −1 padding, rank-sort of 16.

**Checked (CPU only)**: harness small workloads pass; Pallas path matches the reference exactly in interpret mode on both timed shapes and on custom cases (injected subnormals/±0, <16 visible keys, empty sequence); `lower_check` clean; scanner clean.

**Not checked**: nothing ran on a TPU. On-device Mosaic compile (u8→i32 bitcast, bf16 add/sub/min) and all timings are unverified.

**Expected**: decode_h64 ~1.3–2×, mixed_h64 ~1.2–1.8× — an estimate from op counts (far fewer vector ops for dequantization, top-k and sort), not a measurement.
