# gpt-oss-20B full-attention MoE decoder layer, decode (L3)

Run one odd-index (full causal attention) gpt-oss layer for one new token per request. There is no
embedding, final norm, LM head, or in-place cache update. Weights are `[in,out]`; expert matrices are the
**dequantized bf16** form, not MXFP4 blocks and scales. Norm weights alone are float32.

```python
def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    return hidden, new_k, new_v
```

`x`/`hidden` are `[batch,2880]`; caches are `[batch,capacity,8,64]`; new K/V are `[batch,8,64]`.
For request `b`, cached positions `0..seq_lens[b]-1` and the new token at position `seq_lens[b]` are
visible. Unused cache slots contain 300 and must not affect the result.

1. RMSNorm uses float32 statistics, epsilon `1e-5`, and `bf16(weight * normalized)` (not `1+weight`).
2. Biased Q/K/V projections produce 64 query heads and 8 KV heads of width 64. There is no Q/K norm.
3. Apply split-half YaRN RoPE with theta 150000. For `j=0..31`, define
   `c(b)=64*ln(4096/(2*pi*b))/(2*ln(150000))`, `lo=max(c(32),0)`, `hi=min(c(1),63)`, and
   `r=clip((j-lo)/(hi-lo),0,1)` (no floor/ceil). Then
   `inv[j]=(1-r)*150000^(-2j/64)+r*150000^(-2j/64)/32`; the angle is `position*inv[j]` and the
   cosine/sine multiplier is `1+0.1*ln(32)`. Return rotated `new_k` and projected `new_v`.
4. Query head `h` uses KV head `h//8`; QK scale is 0.125. Append `sinks[h]` as one extra logit, subtract
   the combined maximum, softmax, discard sink probability, and aggregate V. Project with biased `wo`
   and add the residual.
5. Apply `post_attention_norm`. Router logits use the biased router projection. Select the top four of
   32 experts first, then softmax only those four logits.
6. For each selected expert, `gu = z @ w_gate_up[e] + b_gate_up[e]`; gate and up are even and odd
   elements. Clamp gate above at 7, up to `[-7,7]`, and compute
   `(up+1) * gate * sigmoid(1.702*gate)`. Apply the biased down projection, multiply by routing weight,
   round to bf16, and accumulate. Add the attention-branch residual.

Matmuls use bf16 operands and float32 accumulation, with HF bf16 rounding after linear/elementwise ops.
If the fourth and fifth router logits differ by less than two bf16 steps of the fourth (0.03 at |logit| 2 to 4), the reference marks that token's entire
`hidden` row NaN; the harness ignores those ambiguous rows. New K/V are never NaN-marked. Workloads are
batch 3/capacity 64 correctness-only, batch 8/capacity 8192, and batch 64/capacity 4096. Tolerance is
`rtol=atol=0.03`, 99.9% of compared elements, calibrated on TPU v7x (see `task.json` coverage).
