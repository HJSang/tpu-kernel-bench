# Qwen3.5 Gated DeltaNet recurrence, prefill (L2)

Run one Qwen3.5-27B linear-attention layer's gated delta rule over a sequence. Inputs are **after** the
packed-QKV convolution and SiLU: `q,k [B,T,16,128]`, `v [B,T,48,128]`. `beta` and the log decay `g`
are already computed float32 tensors `[B,T,48]`; `g <= 0`. The initial state is float32
`[B,48,128,128]`. No convolution, projections, output norm, or output projection is included.

HF uses `repeat_interleave(3, head_axis)`, not tiling: key/query head `h` serves the three consecutive
value heads `3*h`, `3*h+1`, and `3*h+2`. After that mapping, independently for each value head,

```text
q = float32(q) * rsqrt(sum(float32(q)^2) + 1e-6) / sqrt(128)
k = float32(k) * rsqrt(sum(float32(k)^2) + 1e-6)
v, beta, g = float32(v), float32(beta), float32(g)
```

Starting from `S = initial_state`, each token performs, in this order:

```text
S = S * exp(g_t)                                      # decay first
prediction = sum(S * k_t[:, None], axis=key_dim)       # [B,48,128]
delta = (v_t - prediction) * beta_t[..., None]
S = S + k_t[..., :, None] * delta[..., None, :]
o_t = sum(S * q_t[..., None], axis=key_dim)            # read after the update
```

Return `bf16(o)` and the final float32 `S`. The reference uses the sequential recurrence in float64;
solutions may use HF's algebraically equivalent chunk-64 form or another scan. All recurrent arithmetic
is float32 in the baseline, with bf16 rounding only on the returned token outputs.

```python
def run(q, k, v, beta, g, initial_state):
    return out, final_state  # [B,T,48,128] bf16 and [B,48,128,128] f32
```

Workloads are five tokens at odd batch 3, batch 1 x 4096, and batch 4 x 1024. Outputs use
`rtol=0.02, atol=0.002` because the post-normalization query scale makes them small; final state uses
`rtol=0.02, atol=0.005`. Both require 99.9% of elements and are provisional.
