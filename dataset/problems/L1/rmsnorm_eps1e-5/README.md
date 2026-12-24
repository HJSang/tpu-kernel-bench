# RMSNorm, eps 1e-5 (L1)

`out = weight * bf16(x / sqrt(mean(x^2, axis=-1) + 1e-5))`, the Hugging Face `LlamaRMSNorm`:
statistics in float32, the normalized row rounded to bf16, then multiplied by the bf16 weight (bf16
result). No `1 + weight`, no mean subtraction.

```python
def run(x, weight):   # x [rows, hidden] bf16, weight [hidden] bf16
    return out        # [rows, hidden] bf16
```

Workloads cover Llama-3.1-8B hidden size 4096 at decode batch 64 and an 8192-token prefill.
Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
