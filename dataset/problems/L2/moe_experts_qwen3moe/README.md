# Qwen3-MoE selected experts (L2)

For each token `t` and routing slot `k`, let `e = topk_ids[t,k]` and compute

```text
gu       = bf16(x[t] @ w_gate_up[e])
gate, up = split(gu, 768)                 # gate first, up second
y        = bf16(bf16(silu(gate) * up) @ w_down[e])
out[t]  += bf16(y * topk_weights[t,k])
```

This is `Qwen3MoeExperts` for 128 experts, eight choices per token, hidden size 2048 and expert width
768. Weights are stored `[in, out]`, transposed from HF's linear parameters; `w_gate_up` stores the
fused `[gate; up]` projection. Ids are unique within a token. The supplied float32 weights are used as
given. Following HF's expert loop, contributions are rounded to bf16 and accumulated in ascending
expert-id order, with a bf16 rounding after each addition.

```python
def run(x, topk_ids, topk_weights, w_gate_up, w_down):
    return out  # [tokens, 2048] bf16
```

`x` is `[tokens,2048]`; ids and weights are `[tokens,8]`; `w_gate_up` is `[128,2048,1536]`; and
`w_down` is `[128,768,2048]`. The float64 reference loops over experts to bound memory.

Workloads: 37 correctness-only tokens, uniform 2048- and 8192-token prefills, a 2048-token prefill
where half the tokens select experts 0 through 7, and decode batch 64. Tolerance is
`rtol=atol=0.02`, 99.9% of elements, provisional until TPU calibration.
