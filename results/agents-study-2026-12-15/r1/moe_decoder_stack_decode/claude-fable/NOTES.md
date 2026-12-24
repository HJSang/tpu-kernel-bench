# moe_decoder_stack_decode — notes

**Approach (pure XLA, no Pallas).** A float32 splits *exactly* into three bf16 pieces (hi+mid+lo), and
bf16×bf16 products are exact in float32. So every contract matmul (f32 activation × bf16 weight/cache) runs
as ONE bf16 MXU pass with f32 accumulation over the native bf16 weights, with 3× the (tiny) activation
rows — instead of the baseline's multi-pass `HIGHEST` float32 product over weights converted to float32.
Also: no cache concat (own K/V handled separately), exact rank-based routing replaces `top_k` (same tie
order), expert gathers index the flat stacked array. Batch·k ≤ experts (b1, b8): per-token gather as the
baseline, in bf16. Batch·k > experts (b32): dense all-experts batched matmul, no gather.

**Checked (CPU only).** Harness tiny/boundary pass; both MoE paths forced on both, 4 seeds, error ~1e-6;
real layer dims (2 layers b1; 1 layer b3 gather and dense) pass; `lower_check` all null; scan clean.
Nothing was timed on a TPU.

**Expected (unmeasured, bandwidth reasoning).** Each op does a subset of the baseline's memory traffic, so
no workload should be slower. Guess: b1 ~2–4×, b8 ~2–3×, b32 ~2–5× (dense reads 1.2 GB/layer versus a
2.4 GB gather plus re-read). Risks: XLA materialising the `w_gate[l]` slice in the dense path; MXU
utilisation at 96 rows.
