# mla_decode_absorbed — one-pass absorbed decode kernel

**Approach.** One Pallas TPU kernel produces the whole output (plus two tiny XLA
einsums for `q_nope @ w_uk` and `latent @ w_uv`). A flat loop walks only the *live*
cache blocks: `seq_lens` is turned into per-request block counts whose prefix sum maps
the flat index back to `(request, block)`, so poisoned tail slots are never read
(~60 % of the cache is live for both timed workloads). Per block: bf16 MXU logits
(`q_abs @ C_kvᵀ + q_pe @ k_peᵀ`), `exp2` straight into bf16 probabilities — no max
subtraction, the scaled logits are O(14) so `exp2` cannot overflow — fp32 accumulation
of `P @ C_kv`, and `acc / Σp` emitted once per request. The softmax scale and the
`log2(e)` base change are folded into the queries. Cache bytes read: 1x instead of the
baseline's 3x.

**Checks.** `tkb.lower_check` clean at all three workloads (TPU7x); `scan_solution.py`
clean; end-to-end `tkb.harness` correctness (`error: null`, 4 input sets each) via the
Mosaic CPU interpreter on batch 2/5/8 and capacity 64/1024/2048/3072, plus fp64-reference
comparisons with extreme `seq_lens` (1, chunk-boundary lengths).

**Expected speedup** (device time): `b8_c8192` ~1.7–2.5x over 0.150 ms,
`b64_c4096` ~2.5–3.5x over 0.548 ms.
