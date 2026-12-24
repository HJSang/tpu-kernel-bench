# Qwen3-4B decoder layer, decode (L3)

Run one `Qwen3DecoderLayer` for one new token per request. There is no embedding, final norm, or LM
head. Weights are stored `[in, out]` (transposed from HF `nn.Linear`), and all inputs and outputs are
bf16 except integer `seq_lens`.

```python
def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    return hidden, new_k, new_v
```

`x` is `[batch, 2560]`; caches are `[batch, capacity, 8, 128]`; `new_k` and `new_v` are
`[batch, 8, 128]`. For request `b`, position `seq_lens[b]`, apply:

1. `a = rmsnorm(x, attn_norm)`, epsilon `1e-6`; project Q to 32 heads and K/V to 8 heads (Q width
   4096, K/V width 1024). Apply independent per-head RMSNorms `q_norm` and `k_norm` over 128
   channels, **before RoPE**. V has no norm.
2. Apply full rotate-half RoPE to Q and K, theta `1000000`, with no frequency scaling. Return rotated
   `new_k` and unrotated `new_v`; do not modify either cache.
3. Attend to cache slots `0..seq_lens[b]-1` plus the new token. Slots at or beyond `seq_lens[b]`
   contain `POISON=300.0`. Query head `h` uses KV head `h//4`; score scale is `128**-0.5`.
4. `h = x + attention @ wo`, `f = rmsnorm(h, ffn_norm)`, then
   `hidden = h + (silu(f @ w_gate) * (f @ w_up)) @ w_down`. Intermediate size is 9728; no biases.

HF precision: RMSNorm statistics and RoPE tables are float32; normalized values and cos/sin are cast
to bf16 before use. Every Linear, RoPE arithmetic, attention score/scale, softmax result, value
matmul, elementwise MLP operation, and residual has bf16 inputs/outputs; matmul accumulation is
float32 and softmax is float32. The NumPy oracle uses float64 accumulation with those bf16 roundings.

Workloads: correctness-only batch 3/capacity 64 (including empty and full caches); timed batch 8/
capacity 8192 and batch 64/capacity 4096. Tolerance `rtol=atol=0.03` for 99.9% of elements,
provisional pending TPU calibration.
