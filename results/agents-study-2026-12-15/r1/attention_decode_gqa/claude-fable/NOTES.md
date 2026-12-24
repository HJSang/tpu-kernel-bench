# attention_decode_gqa — notes

**Approach.** One Pallas kernel, grid `(batch, capacity/512)`. The caches are reshaped (no data
movement expected) to `[batch, capacity, kv_heads*128]`; the queries become a block-diagonal
`W[32, 1024]`, so each chunk is two MXU matmuls, flash-attention style: `s = W @ Kblk.T` (NT) and
`acc += bf16(p) @ Vblk`, with an online softmax on a dense `[32, 512]` f32 tile (very little VPU work).
The output is the block diagonal of `acc / l`. The contract's double bf16 rounding of the scores is kept.
`seq_lens` is a scalar prefetch: the index map clamps to the last valid chunk (no new DMA) and the body
is skipped, so only the valid prefix is fetched and computed (~37% / ~50% of the cache).
Shapes that are not aligned (e.g. `odd_cache`) take the baseline's plain-JAX path.

**Checked (CPU only, no TPU here).** Harness small check passes; `lower_check` passes for all three
workloads; `scan_solution` clean; Pallas path in interpret mode against `reference.py` on both timed
shapes (two seeds each) and five small aligned shapes with boundary lengths: max error 0.26× tolerance.

**Not measured:** any TPU timing; Mosaic compile on the device; VMEM (≈4.5 MiB budgeted).

**Expectation (estimate, not measurement).** Baseline runs 256 / 2048 sequential tiny matvec
iterations (~9–11 µs each). Mine runs 49 / ~290 active chunks; I expect roughly 3–10× on both
workloads.
