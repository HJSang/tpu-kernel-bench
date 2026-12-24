# Qwen3.5 partial RoPE (L1)

Apply Qwen3.5-27B rotary position embedding independently to Q and K. The layouts are
`q [tokens,24,256]`, `k [tokens,4,256]`, with one text position per token. Only the first 64 of 256
channels rotate (`partial_rotary_factor=0.25`); channels 64 through 255 pass through unchanged.

For `f=0..31`, compute in float32

```text
inv_freq[f] = 1 / (10000000 ** (2*f/64))
angle[t,f] = float32(positions[t]) * inv_freq[f]
cos = bf16(cos(angle)); sin = bf16(sin(angle))       # attention factor is 1
rotate_half(x) = concat(-x[32:64], x[0:32])
out[:64] = x[:64]*cos + rotate_half(x[:64])*sin
out[64:] = x[64:]
```

The cosine/sine values are duplicated across the two 32-channel halves. Products and sums follow HF's
bf16 arithmetic. These are **text-only positions**: the temporal, height, and width position grids are
identical, so Qwen3.5's MRoPE recomposition reduces exactly to this 1-D RoPE; no image sections or
interleaved MRoPE layout are involved.

```python
def run(q, k, positions):       # q [T,24,256] bf16, k [T,4,256] bf16, positions [T] int32
    return q_out, k_out         # same shapes as q and k, bf16
```

Workloads are a seven-token correctness case, an 8192-token prefill, and decode batch 64. Tolerance
`rtol=atol=0.02` on 99.99% of elements, provisional.
