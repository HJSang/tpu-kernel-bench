# QKV projection, per-head Q/K RMSNorm, and RoPE (L2)

This is the Qwen3-4B attention input path. Weights are stored `[in, out]` (transposed from HF
`nn.Linear`), with no biases. Project and round each result to bf16, then reshape Q to 32 heads and
K/V to 8 heads, all with head dimension 128.

Apply Qwen3 RMSNorm independently to each Q and K head, **before RoPE**, with epsilon `1e-6`:
`norm(x,w) = bf16(w * bf16(x * rsqrt(mean(x^2, axis=-1) + 1e-6)))`. V is neither normalized nor
rotated.

For `j = 0,2,...,126`, `inv_freq[j/2] = 1 / 1000000^(j/128)`. Compute position-frequency products,
cosine, and sine in float32; duplicate the 64 frequencies as `[f, f]`; then round `cos` and `sin` to
bf16. With `rotate_half(x) = concat([-x[...,64:], x[...,:64]], axis=-1)`, compute
`x*cos + rotate_half(x)*sin` in bf16 arithmetic. This is split-half RoPE, not interleaved pairs.

```python
def run(x, wq, wk, wv, q_norm, k_norm, positions):
    # x [tokens,2560]; wq [2560,4096]; wk,wv [2560,1024]
    # q_norm,k_norm [128]; positions [tokens] int32
    return q, k, v  # [tokens,32,128], [tokens,8,128], [tokens,8,128], all bf16
```

Workloads: seven tokens for correctness, an 8192-token prefill at positions 0..8191,
and decode batch 64 at positions 39937..40000. Tolerance `rtol=atol=0.02`, 99.9%, provisional.
