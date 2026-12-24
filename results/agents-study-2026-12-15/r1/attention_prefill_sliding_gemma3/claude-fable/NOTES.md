# attention_prefill_sliding_gemma3

**Approach.** One Pallas kernel that computes only the 1024-key band instead of the full T×T scores.
XLA transposes q to `[kv_head, 2, T, 128]` and k/v to `[kv_head, T, 128]`. Grid = (KV head, 1024-row
query block); a head's whole K/V stays resident in VMEM (fetched once per head). Inside a step,
256-row query sub-blocks attend to a 1280-key window sliced from K/V in three pieces
(256 "too old" edge, 768 fully visible, 256 causal), so only the edge pieces are masked. The first
block uses static, shorter windows. Scores, softmax and probabilities never touch HBM.
Rounding follows the contract: f32-accumulated QK → bf16 → ×scale → bf16 → f32 softmax → bf16 → PV → bf16.

**Checked (CPU only, no TPU here).** Harness correctness on all four workloads in interpret mode
(see result below); extra shapes (batch 2, 3 Q heads per KV head, T=700/2100/2500/3072) match the
reference at least as closely as the baseline (~99.9% bit-exact); `lower_check` and `scan_solution` clean.
Not checked: Mosaic compile/VMEM on a real TPU (estimated ~18 MiB; limit set to 48 MiB) and any timing.

**Expected speedup (estimate, unmeasured).** Score elements drop from T² to about 1280·T per head:
~3.6× fewer at 4096, ~6.8× fewer at 8192, and no HBM round-trips for scores. Minus transpose
overhead, I expect roughly 2.5–4× at 4096 and 4–7× at 8192.
