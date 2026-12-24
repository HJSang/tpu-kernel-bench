# attention_decode_gqa — Pallas flash-decode

Approach: one Pallas TPU kernel with grid (batch, cache blocks of 512 tokens). The KV caches are
reshaped for free to [batch, capacity, kv_heads*128], so one block holds every KV head. seq_lens is
scalar-prefetched. The K/V index_map clamps to the request's last valid block, so blocks past seq_len
are never fetched from HBM, and their steps skip compute. At j==0, q goes into a block-diagonal
(q_heads, kv_heads*128) matrix, so scores for all heads take one MXU matmul (the zero terms add
exactly 0), and so does P@V; the right 128-column slice per head is picked at the end. Online
softmax in f32 with the contract's rounding (bf16 scores, then scale, then bf16; bf16 p into the
f32-accumulated PV). Slots >= seq_len are masked.

Checked: CPU interpret on odd_cache (harness), plus a custom test with 32/8 heads, multi-block and
padded capacities against reference.py (max err 0.016, 0 elements out of tolerance); lower_check for
TPU7x passes on all workloads; scan_solution passes.

Expected: memory-bound on valid bytes only. b8: ~99 MB valid KV, about 40-80 us with step overhead,
vs 2.86 ms, so ~30x faster. b64: ~540 MB, about 0.25-0.35 ms vs 17.9 ms, so ~50x faster. The baseline is
slow because of its sequential per-request/per-head maps over the full capacity.
