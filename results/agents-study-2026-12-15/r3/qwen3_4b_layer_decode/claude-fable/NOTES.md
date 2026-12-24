# qwen3_4b_layer_decode — notes

**Approach.** Projections, RoPE, `wo` and the MLP stay on the baseline's XLA path (already near the
weight-streaming floor). Only the KV-cache attention is replaced, by one Pallas kernel (grid = batch):

- caches viewed as `[B, capacity, 1024]` and left in HBM (`pl.ANY`); the kernel DMAs 1024-slot chunks
  with manual double buffering and **only the visible prefix** `ceil(seq_len/1024)` chunks
  (`seq_lens` in SMEM), so masked/poison slots are never read (~45-50% of the cache skipped);
- no concat/transposed copies: two KV heads per MXU product (block-diagonal `[8,256]` queries against
  the `[chunk,256]` lane slice), dense `[8,chunk]` scores, three passes (scores+max, exp+sum, p@V);
- same rounding points as the baseline (bf16 scores, scaled bf16, f32 softmax, bf16 p, f32 accumulate);
  new token's score/value handled in XLA around the kernel.
- capacity not a multiple of 1024 (the small workload) uses the baseline attention unchanged.

**Checked.** scan_solution clean; lower_check null on all workloads; harness untimed check passes;
kernel path verified vs the float64 reference in interpret mode (chunk 128/1024, seq_len 0, partial,
chunk boundaries, full) and on the real b8/ctx8192 shapes. Not run on a TPU.

**Expected.** If the reshape is a free bitcast: ~3x (b8) and ~4-5x (b64). If XLA materialises it as
a copy: still ~1.5-2x on both. Main unknowns: reshape cost, per-chunk DMA/loop overhead.
