# router_topk_softmax_gptoss — approach

One fused Pallas kernel (grid over token blocks, tm=512 for prefill, a single block for decode):
- `x_blk @ w` on the MXU with f32 accumulation, + bias, rounded to bf16 (same as baseline).
- Logits (tm,32) transposed in-kernel to (32,tm) so top-4 is lane-dense: 4 rounds of
  max over sublanes, lowest-index-of-max (matches top_k/stable argsort tie order), mask.
- Softmax over the 4 selected values in f32; ids+weights packed to (8,tm), transposed back and stored
  as (tm,4) int32 / bf16. Odd token counts are padded to 16 rows and sliced (untimed workload only).
- w/b blocks have constant index maps so they are DMA'd once.

Checked: harness CPU check (odd_tokens) passes; my own CPU interpret run at 64 and 8192 tokens vs the
float64 reference: ids exact on all non-tie rows, weights max err 0.002; lower_check clean for all
workloads; scan_solution clean.

Expected: prefill 8192 is HBM-bound on x (47 MB ≈ 17 µs at 2.8 TB/s); fusing removes the separate
logits round-trip and top-k/softmax launches, so ~18-19 µs vs 22.9 µs (~1.2x). Decode b64: one kernel
launch moving ~0.55 MB instead of several XLA ops, ~2 µs vs 4.1 µs (~2x).
