# deepseek_v3_dense_layer_decode: notes

**Approach.** Plain JAX/XLA, no Pallas. The baseline's cost is the per-head expansion of the latent cache
through `w_kvb` (128 x `[B,C,512]@[512,256]`). I absorb it: `q_abs = Wk_h @ q_nope_h` per head, scores =
`cache @ q_abs + k_pe @ q_pe`, then `o = probs^T @ cache` and `attn = o @ Wv_h`. The cache is read by two
batched matmuls (~1/128 of the MXU work); the new token is a separate softmax term, so no cache
concatenation. Dense matmuls (w_qa, w_qb, w_kva, wo, gate/up/down) are the baseline's code unchanged.

**Precision caveat.** The README says "unabsorbed"; absorbing skips the bf16 rounding of expanded K/V.
All matmuls still use bf16 operands + f32 accumulation; f32 intermediates (`q_abs`, `o`) are split into
bf16 hi+lo; scores/probs/outputs round to bf16 as in the reference.

**Checked (CPU only).** Harness small workload passes; `lower_check` null for all three shapes; scan clean.
Full-size vs float64 reference with `harness.check`: b8 x4 seeds, b32 x4 seeds, all pass, 0 elements
outside tolerance, worst error 0.84x the limit (CPU baseline on the small workload: 0.78x).

**Expected speedup (not measured, no TPU).** Attention drops from ~0.55 ms per request to roughly
0.1-0.4 ms total; the remaining ~0.8-1 ms is the unchanged dense part. Estimate: b8 5.17 -> ~1 ms (~4-5x),
b32 18.3 -> ~1.5-2 ms (~9-12x).
