# ragged_paged_attention: approach

A single Pallas kernel call (grid=(1,)) with a manual DMA ring:
- Each sequence gets a VMEM slot. Only its `ceil(kv_len/page_size)` valid pages are DMA'd (one DMA per page, page table in SMEM). Prefetch runs `nslot-1` sequences ahead (about 8 MiB). Shipped fetches every page, one block ahead.
- Compute walks 512-token chunks with an online softmax. Decode tokens use an 8-row query block (all heads of the token) instead of shipped's 32-token block, which is mostly wasted work.
- K and V are split from the interleaved heads with upstream's bitcast/strided-load trick. V rows past `kv_len` are zeroed, so stale VMEM can't inject NaNs. Logits are masked with the finite upstream mask value.
- Tiny untimed shapes use the plain-XLA baseline.

Checked: interpret-mode results match `reference.py` (decode, mixed and multi-chunk cases, max error about 0.005), the harness CPU check passes, `lower_check` passes on all workloads, and the scan is clean. Not run on a TPU.

Expected: decode is about 2–4x faster, because roughly half the HBM bytes are read and there's no 32x redundant query compute; kv1024 about 50–80 us vs 191, kv2048 about 90–150 us vs 307. Mixed: about 2x (10 vs 21 us).
