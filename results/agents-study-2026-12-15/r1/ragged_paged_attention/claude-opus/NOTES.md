# ragged_paged_attention: approach

One Pallas TPU kernel per call, grid=(1,). The cache is viewed as `[pages, page_size, 2*KH*128]`, so each KV head's K and V are 128-lane-aligned column blocks. Only the live pages (`cdiv(kv_len, page_size)`) are DMA'd, one 64 KiB DMA per page, into a VMEM ring of per-sequence slots that is filled several sequences ahead of the compute. All KV heads share one matmul per pass: the query rows go block-diagonally against `[K0|K1]` (256-deep contraction), and the probabilities multiply `[V0|V1]` (256 wide). The online softmax runs over 256-key chunks with f32 logits and accumulators and bf16 MXU inputs.

- Decode (T == S): 4 independent streams each advance one chunk per loop iteration, so their MXU, EUP and XLU latency chains overlap. There is no per-sequence grid-step overhead, and each sequence computes only its 8 query rows (shipped computes 32 query blocks × 4 heads against the full maximum KV length).
- Mixed: the same scheme per sequence, plus a 16-token causal tile path for multi-query sequences.

Checked: the CPU interpret-mode harness passes on all 5 workloads with seeds 0, 7 and 11. Lowering for TPU7x reports no errors. Nothing was run on a TPU.

Expected: decode is bounded by the 64 or 128 MiB of live KV traffic (about 24 or 48 µs at 2.8 TB/s), plus MXU work at M=16 rows. I expect roughly 2–4× faster than shipped on decode_kv1024 and kv2048, and about 1.5–3× on mixed, where launch latency dominates.
