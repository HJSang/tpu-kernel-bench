# gpt-oss sliding causal attention with learned sinks (L2)

Inputs are post-RoPE Q/K and unmodified V. Query head `h` uses KV head `h // 8`; the QK scale is `0.125`.
A query at position `i` attends to keys `j <= i` and `j > i-128`: exactly the current token and at most 127
predecessors.

Append one learned sink logit per query head to each row of scaled QK logits. Subtract the row maximum and
softmax over real keys plus the sink. Discard the sink probability and multiply only the real probabilities by V.
Thus `exp(sink)` affects the denominator but contributes no value vector.

```python
def run(q, k, v, sinks):
    # q [batch, tokens, q_heads, 64] bf16; k/v [batch, tokens, kv_heads, 64] bf16
    # sinks [q_heads] bf16 (as in the checkpoint); q_heads / kv_heads = 8
    return out  # q's shape, bf16
```

QK products and probabilities are rounded to bf16 as in HF; the combined softmax (scores plus sinks) is computed in float32.
The correctness workload uses 150 tokens and 8 query heads / 1 KV head (still groups of 8) so it crosses the window
boundary cheaply. Timed workloads use 64 / 8 heads at 4096 and 8192 tokens. Tolerance `rtol=atol=0.02`, 99.9% of
elements, provisional.
