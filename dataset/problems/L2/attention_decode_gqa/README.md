# Grouped-query decode attention over a contiguous cache (L2)

Each request supplies one already-rotated query token. Its new K/V have already been written at cache
index `seq_lens[b]-1`; attend to **all indices `0..seq_lens[b]-1`, including that current token**.
Every cache slot at or beyond `seq_lens[b]` holds `POISON = 300.0` and must not be read. Query head `h`
uses KV head `h // (q_heads/kv_heads)`.

For each request and query head, over the valid prefix only:

```
scores = bf16(q @ k_cache.T) * (128 ** -0.5)  # bf16 scaled scores
p = bf16(softmax(float32(scores)))
out = bf16(p @ v_cache)                        # float32 accumulation
```

There is no additional causal mask, output projection, dropout, Q/K norm, or RoPE in this problem.

```python
def run(q, k_cache, v_cache, seq_lens):
    # q [batch,q_heads,128]; caches [batch,capacity,kv_heads,128]; seq_lens [batch] int32
    return out  # [batch,q_heads,128] bf16
```

Workloads are Llama-3.1-8B 32/8-head decode at batch 8, capacity 8192 and batch 64, capacity 4096,
with uneven valid lengths. Tolerance `rtol=0.02`, `atol=0.02`, 99.9% of elements, calibrated on TPU v7x (see `task.json` coverage).
