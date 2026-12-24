# attention_decode_gqa — notes

**Approach.** One Pallas kernel, grid `(batch, capacity/512)`. The cache is reshaped (free) to
`[batch, capacity, kv_heads*128]`, so every KV head sits on its own 128-lane column group. The query is
embedded block-diagonally (`[32, 1024]`), so `qbig @ K_blockᵀ` gives exactly the `[32, 512]` per-head
scores and `p @ V_block` gives the answer in column group `h//4` — no de-interleave, no transpose copy.
Flash-style online softmax across blocks; bf16 score rounding as in the contract. `seq_lens` is a
scalar-prefetch operand: blocks past the valid prefix are skipped (`pl.when`) and their block index is
clamped so they are not fetched. Shapes the kernel does not cover (`odd_cache`) use the baseline code.

**Checked (CPU only, no TPU available).** Harness `odd_cache`: pass (baseline path). Kernel in interpret
mode vs the float64 reference on 32/8- and 16/8-head shapes with lengths 1, 2, block-boundary and full:
pass, max error one bf16 ulp. `lower_check`: all three workloads lower. `scan_solution`: clean.

**Expected speedup (estimates, not measured).** The baseline runs 32 heads × full capacity; this reads
each valid cache row once for all heads. b8/cap8192: roughly 5–10× (37% valid rows). b64/cap4096: roughly
5–10× (50% valid). Unverified risk: Mosaic compile/VMEM on the real device (~4 MiB of blocks).
