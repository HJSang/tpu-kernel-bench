# deepseek_v3_dense_layer_decode

**Approach.** The projections (q_a, q_b, kv_a, wo, MLP) and the norms/RoPE stay as the baseline's XLA code. They are weight-streaming bound, about 1.17 GB, roughly 0.42 ms at 2.8 TB/s. Attention runs in one Pallas kernel and stays unabsorbed, as the contract asks. The grid is (head-block of 16, batch, 512-row cache chunk), with `seq_lens` scalar-prefetched:
- Chunks past `seq_len` are skipped, and their block index is clamped so nothing is re-fetched. The baseline instead expands KV over all 4097 slots for every request.
- The new token is spliced into the chunk at row `seq_len`, so the cache is never copied.
- Per chunk: K and V come from the latent times the head-block's K/V columns of `w_kvb` (permuted once in the wrapper), rounded to bf16. Scores use the MXU (K times a block-diagonal q, plus k_pe·q_pe), then bf16 rounding of scores and scale as in the reference. Softmax is online in f32; PV is bf16 with f32 accumulation.

**Checked.** CPU interpret: harness correctness workload passes. Extra checks against reference.py (cap 64 with seq_len=cap; cap 1024 with multi-chunk lengths 0/511/513/1024) show 0 elements out of tolerance. lower_check passes for TPU7x on all workloads; scan_solution is clean.

**Expected.** Computed cache rows drop from 4097·B to the valid length: 33 vs 72 chunks for b8, 114 vs 288 for b32. Estimates: b8 about 1.2 ms vs 5.17 (about 4x), b32 about 3 ms vs 18.3 (about 5x). These are not measured; no TPU here.
