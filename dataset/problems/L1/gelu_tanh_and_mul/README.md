# Gemma 3 GELU-tanh and multiply (L1)

Split the last dimension into `gate = gate_up[..., :21504]` and `up = gate_up[..., 21504:]`; gate comes
first. With `c = sqrt(2 / pi)`, compute

`out = bf16(bf16(0.5 * gate * (1 + tanh(c * (gate + 0.044715 * gate^3)))) * up)`.

This is Hugging Face `GELUTanh` (`nn.functional.gelu(..., approximate="tanh")`) followed by the
elementwise up product in `Gemma3MLP`, not exact erf GELU and not SwiGLU. The activation and product
are each bf16, as in HF.

```python
def run(gate_up):   # gate_up [tokens, 2 * 21504] bf16, gate first
    return out      # [tokens, 21504] bf16
```

Workloads cover Gemma-3-27B at decode batch 64 and a 4096-token prefill. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x),
provisional.
