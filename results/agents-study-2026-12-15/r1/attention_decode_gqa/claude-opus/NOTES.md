# attention_decode_gqa — approach

The caches are reshaped for free to [batch, capacity, kv_heads*128], so a
KV block is a dense (512, 1024) tile. The 32 query heads go into a block-diagonal Q [32, 1024] (head h
nonzero only in its KV head's 128 lanes), so one MXU matmul gives every head's scores against its own
KV head. A second matmul P@V produces [32, 1024], and the diagonal blocks are pulled out at the end. The
softmax is online (f32 m/l/acc), with scores rounded to bf16 before and after scaling, as the contract
says. Grid is (batch, kv_blocks). seq_lens is scalar-prefetched. The K/V index_map clamps to the last
valid block, so blocks past seq_len are never DMA'd, and `pl.when` skips their compute. Positions past
the length inside a block are masked.

Checked: CPU interpret on odd_cache, a multi-block 32/8-head test against reference.py (max
err 1 bf16 ulp), lower_check for all workloads, scan_solution.

Expected: only the valid prefix is read (~99 MB at b8, ~540 MB at b64), so it should run near the HBM
bound plus per-step overhead: roughly 0.05–0.1 ms vs 2.86 ms (b8) and 0.25–0.35 ms vs 17.9 ms (b64).
That is a ≥25x speedup on both.
