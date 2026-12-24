# Gemma 3 RMSNorm with `1 + weight` (L1)

`out = bf16(x_float32 * rsqrt(mean(x_float32^2, axis=-1) + 1e-6) * (1 + weight_float32))`, the
Hugging Face `Gemma3RMSNorm`. The mean, normalization, and weight multiply are all float32. Unlike
Llama RMSNorm, there is no bf16 cast between normalization and the weight multiply. There is no mean
subtraction, and the stored norm weights are near zero.

```python
def run(x, weight):   # x [rows, hidden] bf16, weight [hidden] bf16
    return out        # [rows, hidden] bf16
```

Workloads cover Gemma-3-27B hidden-size 5376 norms at decode batch 64 and an 8192-token prefill, plus
q/k norm over head dimension 128 with rows = tokens x query heads. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x),
provisional.
