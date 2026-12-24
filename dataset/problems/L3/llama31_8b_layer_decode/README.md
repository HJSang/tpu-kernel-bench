# Llama-3.1-8B decoder layer, decode (L3)

Run one `LlamaDecoderLayer` for one new token per request. There is no embedding, final norm, or LM
head. Weights are stored `[in, out]` (transposed from HF `nn.Linear`), and all inputs and outputs are
bf16 except integer `seq_lens`.

```python
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    return hidden, new_k, new_v
```

`x` is `[batch, 4096]`; caches are `[batch, capacity, 8, 128]`; `new_k` and `new_v` are
`[batch, 8, 128]`. For request `b`, position `seq_lens[b]`, apply:

1. `a = rmsnorm(x, attn_norm)`, with epsilon `1e-5`; project Q to 32 heads and K/V to 8 heads.
2. Apply full 128-dimensional rotate-half RoPE to Q and K, theta `500000`. Llama-3 scaling uses
   original context 8192, factor 8, low/high frequency factors 1/4: wavelengths above 8192 divide
   frequency by 8, wavelengths in `[2048,8192]` use HF's smooth interpolation, shorter ones are
   unchanged. Return rotated `new_k` and unrotated `new_v`; do not modify either cache.
3. Attend to cache slots `0..seq_lens[b]-1` plus the new token. Slots at or beyond `seq_lens[b]`
   contain `POISON=300.0`. Query head `h` uses KV head `h//4`; score scale is `128**-0.5`.
4. `h = x + attention @ wo`, `f = rmsnorm(h, ffn_norm)`, then
   `hidden = h + (silu(f @ w_gate) * (f @ w_up)) @ w_down`. Intermediate size is 14336; no biases.

HF precision: RMSNorm statistics and RoPE tables are float32; normalized values and cos/sin are cast
to bf16 before use. Every Linear, RoPE arithmetic, attention score/scale, softmax result, value
matmul, elementwise MLP operation, and residual has bf16 inputs/outputs; matmul accumulation is
float32 and softmax is float32. The NumPy oracle uses float64 accumulation with those bf16 roundings.

Workloads: correctness-only batch 3/capacity 64 (including empty and full caches); timed batch 1/
capacity 8192, batch 8/capacity 8192, and batch 64/capacity 4096. Tolerance `rtol=atol=0.03` for
99.9% of elements, provisional pending TPU calibration.
