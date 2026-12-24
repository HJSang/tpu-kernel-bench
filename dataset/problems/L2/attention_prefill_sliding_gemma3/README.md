# Gemma 3 prefill sliding-window GQA attention (L2)

Compute causal sliding-window attention on already RoPE-transformed Q/K/V, without the output
projection. Query head `h` uses KV head `h // (q_heads // kv_heads)` (Gemma: 32 Q heads, 16 KV heads,
so `h // 2`). For query position `i`, exactly keys `i-1023 <= j <= i` are allowed: current token plus
1023 predecessors. The score scale is `1/sqrt(168)`, from `query_pre_attn_scalar`, not `1/sqrt(128)`.

Match HF eager attention's rounding: bf16 QK matmul and scaled scores; add the finite bf16 dtype
minimum outside the mask; softmax in float32; cast probabilities to bf16; then a bf16 probability-value
matmul. There is no softcap, sink, dropout, padding, or cache. The reference loops over batch and query
heads and processes 128 query rows at a time to bound CPU memory.

```python
def run(q, k, v):
    # q [batch, tokens, q_heads, 128] bf16
    # k, v [batch, tokens, kv_heads, 128] bf16
    return out  # [batch, tokens, q_heads, 128] bf16
```

Two correctness workloads, 1100 tokens each (longer than the window), 2 Q heads sharing 1 KV head: random
inputs, and q = 0 with v zero except two spikes, so the queries just past each spike must output 0.
Timed workloads are Gemma-3-27B prefills of 4096 and 8192 tokens. Tolerance `rtol=0.02`, `atol=0.02`,
99.9% of elements, calibrated on TPU v7x (see `task.json` coverage; TPU baselines land 1 to 2 bf16
steps away).
