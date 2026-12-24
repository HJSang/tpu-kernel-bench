# gpt-oss YaRN RoPE (L1)

Apply gpt-oss rotary embeddings to already projected Q and K. The head dimension is 64, all dimensions rotate,
and the layout is split-half, not interleaved:

```python
def run(q, k, positions):  # q [tokens, 64, 64], k [tokens, 8, 64] bf16; positions [tokens] int32
    return q_out, k_out   # same shapes as q and k, bf16
```

For `j = 0..31`, `p[j] = 150000 ** (2*j/64)`. With
`correction(n) = 64*log(4096/(n*2*pi))/(2*log(150000))`, use `lo = max(correction(32), 0)`,
`hi = min(correction(1), 63)` (no truncation), and `ramp = clip((arange(32)-lo)/(hi-lo), 0, 1)`.
Then `inv_freq = (1-ramp)/p + ramp/(32*p)` and `attention_factor = 1 + 0.1*log(32)`.
The phase is `positions[:, None] * inv_freq`; both cosine and sine are multiplied by `attention_factor`.
Frequencies and trigonometry are float32; cosine/sine and the bf16 rotation products and add/subtract round to bf16.
For either input `x`, `x1, x2 = x[..., :32], x[..., 32:]` and
`rope(x) = concat(x1*cos-x2*sin, x2*cos+x1*sin, axis=-1)`.

Workloads: 37 odd tokens with positions beyond 4096, an 8192-token prefill, and decode batch 64 with positions
through 131000. Tolerance `rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.
