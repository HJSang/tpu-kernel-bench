# Approach

`run()` keeps the baseline's projections, norms, RoPE, MLP and all bf16 rounding points, and replaces only
the attention: the baseline builds a full `[tokens, tokens]` f32 score matrix per query head and masks it
to the 1024-token window (~tokens/1024 x wasted score/PV flops plus a multi-GB score tensor in HBM).

New `sliding_attention`: cut queries into blocks of BQ=512, so a block sees at most BQ+1023 positions =
exactly three aligned 512-key blocks (far triangle, middle dense, near causal). Keys/values are made
head-major with 2*BQ zero blocks of front padding so block `i` is a plain slice `[i*BQ : i*BQ+3*BQ]`;
q/k/v are batched over the 32 heads (GQA handled by `take` with `head//2`). Per block: one batched bf16
matmul, bf16 score rounding, bf16 scale (168^-0.5), exact mask, f32 softmax, bf16 probs, one batched PV
matmul. Score/PV flops at 8192 tokens: 24 vs 64 block-pairs, and the score tensor is 3x smaller.

# Checks

- `validation/scan_solution.py`: clean.
- `--no-time --untimed-only` on CPU (1100 tokens, 4 input sets): `error: null`. Error budget on the f64
  oracle now matches the baseline exactly (fraction outside tolerance 1.3e-5 vs 1.3e-5, worst ratio 1.4).
- `lower_check`: all three workloads lower for TPU v7x (`null`).
- Attention verified against NumPy for T in {512,1024,1100,2048,4096,8192}.

# Expected speed

Attention is ~31% of the baseline at 4096 and ~47% at 8192 (linear fit of the two baseline times).
Expect ~1.15x on prefill_4096 and ~1.45x on prefill_8192; the rest of the layer is unchanged.
