# gpt-oss routed MoE block, dequantized bf16 experts (L2)

This is the complete `GptOssMLP` routed block (no residual and no shared expert). All matrices use `[in, out]`
layout. The 32 expert matrices are already dequantized to bf16; MXFP4 is not part of this problem.

```python
def run(x, w_router, b_router, w_gate_up, b_gate_up, w_down, b_down):
    # x [tokens, 2880]; w_router [2880, 32], b_router [32]
    # w_gate_up [32, 2880, 5760], b_gate_up [32, 5760]
    # w_down [32, 2880, 2880], b_down [32, 2880]; all inputs bf16
    return out  # [tokens, 2880] bf16
```

First compute `logits = bf16(x @ w_router + b_router)`, take the top four logits in descending order, and softmax
only those four. For each selected route `(token n, slot j, expert e)`:

```text
gu    = bf16(x[n] @ w_gate_up[e] + b_gate_up[e])
gate  = min(gu[0::2], 7)                 # even = gate, no lower clamp
up    = clip(gu[1::2], -7, 7)            # odd = up
gated = bf16((up + 1) * gate * sigmoid(1.702 * gate))
y     = bf16(gated @ w_down[e] + b_down[e])
out[n] = bf16(out[n] + bf16(routing_weight[n,j] * y))
```

The sigmoid and activation products also round to bf16. Expert contributions are visited in ascending expert order,
matching HF's bf16 `index_add_`. If the fourth- and
fifth-largest router logits differ by less than two bf16 steps of the fourth (0.03 at |logit| 2 to 4), the reference marks that token's entire output row NaN so
the ambiguous routing decision is not compared.

Workloads: 7 odd tokens, decode batch 64, and a 4096-token prefill. Tolerance `rtol=atol=0.02`, 99% of compared
elements, calibrated on TPU v7x (see `task.json` coverage).
