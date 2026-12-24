# attention_decode_gqa — notes

**Approach.** One Pallas kernel, grid `(batch, capacity/512)`. The cache is only reshaped to
`[B, capacity*8, 128]` (no transpose); each step takes a 512-position slab `[4096, 128]` of K and V.
Per step: `S = Q[32,128] @ K_blkᵀ` (MXU, bf16→f32), bf16 score rounding + scale as in the contract, one
int32 compare against a constant table (own KV head and position < seq_len) + select, online softmax
(running max/sum in VMEM), `acc += bf16(p) @ V_blk` (MXU). Blocks beyond `seq_lens[b]` are skipped with
`pl.when`, and their block index (scalar-prefetch lookup) repeats the last valid block, so nothing new
should be fetched. Other shapes (odd_cache) use the baseline's plain-JAX code.

**Checked (CPU only).** Harness untimed check passes; `lower_check` is null on all three
workloads; scan passes. Interpret-mode runs at both timed shapes (one input set each) and extra
edge lengths (1, 2, 511–513, full): worst error 0.26× tolerance, same level as the baseline.

**Not verified.** Mosaic compilation, VMEM use (limit set to 48 MiB, est. ~13 MiB) and all timings.

**Expected speedup (unmeasured estimate).** The baseline makes 256/2048 sequential per-head passes over
strided head slices; this reads each valid slab once. Roughly 3–8× on both workloads.
