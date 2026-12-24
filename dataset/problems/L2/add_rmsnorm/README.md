# Fused residual add + LlamaRMSNorm (L2)

First update and return the residual stream, then normalize it with epsilon `1e-5`:

```
h = bf16(residual + x)
out = weight * bf16(h / sqrt(mean(h^2, axis=-1) + 1e-5))
```

The mean and reciprocal square root are float32. As in Hugging Face `LlamaRMSNorm`, the normalized
value is cast to bf16 before multiplication by the bf16 weight. There is no `1 + weight` and no mean
subtraction.

```python
def run(residual, x, weight):  # residual, x [rows, hidden] bf16; weight [hidden] bf16
    return out, h              # both [rows, hidden] bf16, in this order
```

Workloads cover Llama-3.1-8B hidden size 4096 at decode batch 64 and an 8192-token prefill.
Tolerance `rtol=atol=0.02`, 99.9% of elements, provisional.
