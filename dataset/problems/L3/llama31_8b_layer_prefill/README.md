# Llama-3.1-8B decoder layer, prefill (L3)

Run one causal `LlamaDecoderLayer` over `[batch, tokens, 4096]` hidden states, with no KV cache,
embedding, final norm, or LM head. Weights are stored `[in, out]` (transposed from HF `nn.Linear`).

```python
def run(x, attn_norm, ffn_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    return hidden, k, v
```

Outputs are bf16: `hidden` has the input shape, `k` is post-RoPE `[batch, tokens, 8, 128]`, and `v`
is unrotated `[batch, tokens, 8, 128]`. Positions are `0..tokens-1` in every request.

1. `a = rmsnorm(x, attn_norm)`, epsilon `1e-5`; project Q to 32 heads and K/V to 8 heads, all with
   head dimension 128 and no bias.
2. Apply full rotate-half RoPE to Q and K, theta `500000`. Llama-3 scaling uses original context
   8192, factor 8, and low/high frequency factors 1/4. Frequencies with wavelength above 8192 are
   divided by 8; wavelengths in `[2048,8192]` use HF's smooth interpolation; others are unchanged.
3. Causal grouped-query attention: token `t` attends to keys `0..t`, query head `h` uses KV head
   `h//4`, and score scale is `128**-0.5`.
4. `h = x + attention @ wo`, `f = rmsnorm(h, ffn_norm)`, then
   `hidden = h + (silu(f @ w_gate) * (f @ w_up)) @ w_down`. Intermediate size is 14336.

HF precision: RMSNorm statistics and RoPE tables are float32; normalized values and cos/sin are cast
to bf16 before use. Every Linear, RoPE arithmetic, attention score/scale, softmax result, value
matmul, elementwise MLP operation, and residual has bf16 inputs/outputs; matmul accumulation is
float32 and softmax is float32. The NumPy oracle uses float64 accumulation with these bf16 roundings,
per-head/query-chunk attention, and token-chunk MLPs to bound memory.

Workloads: correctness-only batch 2/tokens 19, then timed `1 x 2048` and `1 x 8192`. Tolerance
`rtol=atol=0.03` for 99.9% of elements, provisional pending TPU calibration.
