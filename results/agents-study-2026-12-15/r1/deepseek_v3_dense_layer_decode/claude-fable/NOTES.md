# deepseek_v3_dense_layer_decode

**Approach.** Dense matmuls, norms and RoPE stay in XLA (as the baseline). The 128-head attention loop
is one Pallas kernel, grid (batch, 16 head-groups). A step holds one request's latent cache (4 MB) in
VMEM, expands K and V for 8 heads in 256-row chunks (de-interleaved `w_kvb`), scores them against a
block-diagonal query on the MXU, does the float32 softmax over `[8, capacity]`, then PV against the V
kept in VMEM. Expanded KV never touches HBM. Chunks wholly beyond `seq_lens[b]` are skipped with
`pl.when` (41-46% of chunks run on the timed workloads). The new token is handled as a separate term.
Still unabsorbed, with the contract's bf16 rounding points (kv, scores, probs, PV).

**Checked (CPU only, nothing timed).** Harness small workload passes; `lower_check` null for all three;
scan clean. Interpret mode against `reference.py` at capacity 768/1024 (chunk boundaries 255/256/257)
and at the real b8/ctx4096 shape: passes, error below the baseline's.

**Expected (unmeasured estimates).** b8: about 1.5-2.5 ms vs 5.17 (2-3x). b32: about 4-8 ms vs 18.3
(2-4x). Reasoning: under half the matmul flops, and no ~75 MB/head HBM round trip. Scoped VMEM estimated
~23 MB (limit set to 48 MB); not verifiable here.

**Not done.** Absorbed attention (folding `w_kvb` into q) would be far faster, but the README says
"Use unabsorbed attention".
