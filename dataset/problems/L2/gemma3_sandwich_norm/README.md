# Gemma 3 post-attention sandwich norms (L2)

The Hugging Face `Gemma3DecoderLayer` post-attention path is

```
post = rmsnorm(attn_out, post_attention_weight)
h = bf16(residual + post)
x_ffn = rmsnorm(h, pre_feedforward_weight)
```

where `rmsnorm(x, w) = bf16(x_float32 * rsqrt(mean(x_float32^2) + 1e-6) * (1 + w_float32))`, reducing
over the last dimension. The post-attention norm is **before** the residual addition. Both norm
weights are stored near zero. Return both the residual result and the feedforward input.

```python
def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    # attn_out, residual [tokens, 5376] bf16; weights [5376] bf16
    return h, x_ffn  # both [tokens, 5376] bf16
```

Workloads cover Gemma-3-27B at decode batch 64 and an 8192-token prefill. Tolerance `rtol=atol=0.02`,
99.9% of elements, provisional.
