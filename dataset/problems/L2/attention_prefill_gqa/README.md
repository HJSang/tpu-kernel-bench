# Causal grouped-query prefill attention (L2)

Inputs are after RoPE: `q` has 128-wide query heads, while `k` and `v` have KV heads. Query head `h`
uses KV head `h // (q_heads/kv_heads)` (consecutive groups, not round-robin). For each batch and head,

```
scores = bf16(q @ k.T) * (128 ** -0.5)       # bf16 scaled scores
scores[key > query] = finfo(bfloat16).min    # full causal mask, no padding or sliding window
p = bf16(softmax(float32(scores), axis=-1))
out = bf16(p @ v)                            # float32 accumulation
```

There is no output projection, dropout, softcap, sink, Q/K norm, or RoPE in this problem. K is already
rotated and V is not rotated.

```python
def run(q, k, v):  # q [batch,tokens,q_heads,128]; k,v [batch,tokens,kv_heads,128], all bf16
    return out     # [batch,tokens,q_heads,128] bf16
```

Workloads: odd 37-token 4/2-head GQA; Llama-3.1-8B 32/8 heads at batch 1, lengths 2048 and 8192;
Qwen3-30B-A3B 32/4 heads at batch 4, length 2048. Tolerance `rtol=0.02`, `atol=0.02`, 99.9% of
elements, calibrated on TPU v7x (see `task.json` coverage).
