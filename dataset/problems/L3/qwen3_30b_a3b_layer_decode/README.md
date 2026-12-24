# Qwen3-30B-A3B decoder layer, one-token decode (L3)

```python
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_router, w_gate_up, w_down):
    return out, new_k, new_v
```

Run one `Qwen3MoeDecoderLayer`: `h = x + attention(rmsnorm(x))`, then
`out = h + moe(rmsnorm(h))`. Shapes and dtypes are in `task.json`. All projection weights are stored
`[in,out]`, transposed from HF. There are 32 query heads and four KV heads of width 128, 128 experts
with top-8 routing, hidden size 2048 and expert width 768.

1. RMSNorm uses epsilon `1e-6`, float32 statistics, a cast of the normalized value to bf16 before
   multiplication by the bf16 weight, and bf16 output. Apply `attn_norm`, then the Q/K/V projections
   without biases. Apply `q_norm` and `k_norm` independently over each head before RoPE; V is not
   normalized.
2. RoPE uses theta `1000000`, all 128 dimensions, and half-split rotation
   `[-x[64:], x[:64]]`, not interleaving. The new token is at position `seq_lens[b]`. Frequencies and
   trigonometry are float32; cosine and sine are cast to bf16 before the bf16 products and sum.
   Return the resulting `new_k` and the bf16 projected `new_v`, each `[batch,4,128]`.
3. Attend to cached positions `0 .. seq_lens[b]-1` plus the rounded new K/V. Query head `h` uses KV
   head `h//8`. Scores use scale `128**-0.5`; softmax is float32 and probabilities are cast to bf16
   before multiplication by V. Cache slots at or beyond `seq_lens[b]` contain `POISON=300` and must
   not be read. Project the flattened context with `wo`, then add the original residual in bf16.
4. Apply `ffn_norm`. Router logits are bf16; compute a float32 full softmax, stable descending top-8
   (lowest id first on equality), renormalize the selected probabilities, and cast weights to bf16.
5. For selected expert `e`, split `bf16(f @ w_gate_up[e])` into gate then up. Compute
   `y = bf16(bf16(silu(gate) * up) @ w_down[e])`. Round each `y * routing_weight` to bf16 and
   accumulate in ascending expert-id order with bf16 additions. Add the post-attention residual.

If the sorted 8th and 9th router logits differ by less than two bf16 steps of the 8th logit (a valid solution may round a logit to a neighbour), the reference sets
that token's entire `out` row to NaN; the harness skips it. `new_k` and `new_v` precede routing and
remain checked.

Workloads are batch 3/capacity 64 correctness-only (including empty and full caches), batch
8/capacity 4096, and batch 64/capacity 2048. Tolerance is `rtol=atol=0.03`, 99.9% of elements,
provisional until TPU calibration. The float64 reference loops over requests, query heads and experts
to bound memory. Do not modify the input caches.
