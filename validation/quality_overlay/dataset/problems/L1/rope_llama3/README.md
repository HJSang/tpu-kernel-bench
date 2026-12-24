# Llama-3.1 RoPE (L1)

Apply full-width Llama-3 RoPE independently at every token and head. The 64 base inverse frequencies
are `inv0[i] = 500000 ** (-2*i/128)`. With `wavelength = 2*pi/inv0`, wavelengths above 8192 use
`inv0/8`, wavelengths below 2048 use `inv0`, and the inclusive middle interval uses

```
smooth = (8192/wavelength - 1) / (4 - 1)
inv = (1-smooth) * (inv0/8) + smooth * inv0
```

For each position, duplicate the 64 frequencies into two halves, compute float32 cos/sin, then cast
both to bf16. If `rotate_half(z) = concat(-z[...,64:], z[...,:64])`,

```
q_out = q*cos + rotate_half(q)*sin
k_out = k*cos + rotate_half(k)*sin
```

This is split-half, not interleaved-pair rotation. Eager bf16 products and sums are rounded to bf16.

```python
def run(q, k, positions):  # q [tokens,32,128], k [tokens,8,128] bf16; positions [tokens] int32
    return q_out, k_out    # same shapes, bf16
```

Workloads: an odd 37-token set including positions 0 and beyond 8192, an 8192-token prefill with
positions `0..8191`, and decode batch 64 with positions `130937..131000`. Tolerance
`rtol=atol=0.02` (99.99% of elements, none beyond 10x), provisional.

The odd-token case includes a synthetic cancellation check at position 4 in every head of Q and K.
For channels 0 and 64, the products of 36.75 and 31.75 with the rounded cosine and sine round to the same bfloat16 value. Rounding only after subtraction leaves a residual of 0.0869140625 in magnitude.
The exact-real formula evaluated in float64 gives a residual of about 0.0071, within the unchanged absolute tolerance of 0.02.

An earlier stress input used 27.75 and 17.75 at position 1. Its bfloat16 reference gives zero, while the exact-real formula gives a residual of about 0.0574.
This exceeds tolerance and the exact-real check misses the late-rounding mutant on that input. We retain this case separately in `tests/test_quality.py` to document the precision difference.
