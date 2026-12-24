# SwiGLU MLP (L2)

`out = (silu(x @ w_gate) * (x @ w_up)) @ w_down`, the Hugging Face `LlamaMLP` / `Qwen3MLP` forward.
Weights are stored `[in, out]` (transposed from HF's `nn.Linear`). bf16 inputs and output; any
accumulation order; intermediates may stay in float32 (HF rounds each to bf16, the tolerance allows
either).

```python
def run(x, w_gate, w_up, w_down):   # x [tokens, hidden]; w_gate, w_up [hidden, intermediate]; w_down [intermediate, hidden]
    return out                      # [tokens, hidden] bf16
```

Workloads: Llama-3.1-8B (4096 -> 14336) at decode batch 1 and 64 and a 4096-token prefill, and
Qwen3-4B (2560 -> 9728) at an 8192-token prefill. Decode is weight-streaming bound, prefill MXU bound.
Tolerance `rtol=atol=0.02`, 99.9% of elements, calibrated on TPU v7x (see `task.json` coverage).
