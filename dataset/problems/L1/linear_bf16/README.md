# Bias-free bf16 linear (L1)

`out = bf16(x @ w)` with float32 accumulation and no bias. Weights are stored `[in, out]`
(transposed from Hugging Face's `nn.Linear`).

```python
def run(x, w):   # x [rows, in_features], w [in_features, out_features], both bf16
    return out   # [rows, out_features] bf16
```

Timed shapes are Llama-3.1-8B fused QKV (4096 -> 6144, 8192 rows) and o_proj (4096 -> 4096,
64 rows), Gemma-3-27B down_proj (21504 -> 5376, 2048 rows), DeepSeek-V3 q_b_proj
(1536 -> 24576, 2048 rows), and Qwen3-4B LM head (2560 -> 151936, 64 rows). Tolerance
`rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
