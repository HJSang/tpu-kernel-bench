# NOTES — moe_experts_deepseek_ep_shard

**Approach.** One `jax.jit` program, no Pallas:
1. Group the 8 routes per token by local expert: one sort of the composite key `expert*R + route`
   (invalid routes sort last and are masked by a zeroed route weight).
2. Per-expert route blocks padded to a static capacity `C ≈ 1.5·tokens/32 + 8`, rounded to 8
   (200 at 4096 tokens = 6.5σ over the Binomial(tokens, 1/32) count; `min(C, tokens)` at 64/5).
3. One batched `[32,C,7168] × [32,7168,2048]` bf16 gate/up pair, SiLU with the reference's bf16
   rounding stages, then `[32,C,2048] × [32,2048,7168]` down. Weights stream from HBM once.
4. Weighted contributions `bf16(y·w)`, scattered back. Small batches (≤512 tokens) sum in ascending
   expert order with the reference's per-step bf16 rounding; prefill sums once in f32 (≤8 routes/token).
5. Shared expert = dense MLP on all tokens, one final bf16 add.

**Checked.** `scan_solution` clean; TPU7x lowering clean for all 3 workloads; CPU float64 checks vs
`reference.py` at 5/64/1024/4096 tokens, 1–3 seeds each: 0 elements outside tolerance, worst error
0.73 of the limit; harness end-to-end on a scaled-down task copy.

**Expected.** Decode ≈1.2–1.8 ms (2.9 GB of weight streaming, ~1 ms floor) → 4–6×; prefill ≈2.5–4 ms
(0.9 TFLOP + 3.7 GB) → 130–200× faster than the baseline.
