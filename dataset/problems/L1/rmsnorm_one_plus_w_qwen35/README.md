# Qwen3.5 decoder RMSNorm with `1 + weight` (L1)

Qwen3.5-27B `Qwen3_5RMSNorm`, hidden width 5120 and epsilon 1e-6:

```text
n = float32(x) * rsqrt(mean(float32(x)^2, axis=-1, keepdims=True) + 1e-6)
out = bf16(n * (1.0 + float32(weight)))
```

The parameter is zero-centered: use `1 + weight`, not `weight`. There is no mean subtraction. The
normalized value is **not** cast to bf16 before the weight product; the only output cast follows the
float32 product. This is the same computation and rounding order as HF `Gemma3RMSNorm`, instantiated
here with Qwen3.5-27B's shapes and model id.

```python
def run(x, weight):   # x [rows,5120] bf16; zero-centered weight [5120] bf16, typically near 0
    return out        # [rows,5120] bf16
```

Workloads are 37 odd rows, decode batch 64, and an 8192-row prefill. Tolerance `rtol=atol=0.02` on 99.99% of elements, provisional.
