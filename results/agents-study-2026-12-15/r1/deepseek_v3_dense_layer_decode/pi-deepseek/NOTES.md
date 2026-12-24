# NOTES — deepseek_v3_dense_layer_decode

**Approach.** One `jax.jit` graph, no Pallas. The win is MLA *absorption*: the baseline expands
`kv = latent @ w_kvb[:, 256h:256h+256]` per (batch, head) — ~1.1 TFLOP (b8) / 4.4 TFLOP (b32) plus
gigabytes of `[B,heads,ctx,256]` traffic. For one decode query the same math follows by absorbing
`w_kvb` into the query:

- `q_abs[b,h,:] = q_nope[b,h,:] @ w_kvb[:, 256h:256h+128]` (a small batched matmul),
- `score = q_abs·latent + q_pe·pos` — the latent cache is read once, not 128 expanded copies,
- `out = (probs @ latent) @ w_kvb[:, 256h+128:256h+256]` back to 128 dims.

The new token is one extra score column, so no cache copy is built. The rest mirrors the baseline
op-for-op: fp32 RMSNorm + bf16 rounding, bf16 matmuls with fp32 accumulation, bf16 rope, fp32 softmax
with bf16 probs, `(1+0.1 ln40)^2/sqrt(192)` scale.

**Checked.** Scan clean, `lower_check` null, full CPU harness check (all 4 input sets per workload)
`error: null`. Error vs the f64 oracle matches the baseline's own profile (b8 p99.9 0.52 vs 0.48 of the
limit; b32 max 0.99, 0 outside); `new_c_kv`/`new_k_pe` bit-exact.

**Expected.** ~1.17 GB of weight streaming (+ ~0.5 GB cache traffic at b32): ~0.45/0.6 ms floor vs
5.17/18.33 ms, so ~4-6x (b8) and ~10-20x (b32).
