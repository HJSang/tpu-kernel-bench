"""Plain JAX: per-token-group e4m3 activation quantization, e4m3 values converted to float32 with one 2-D
float32 dot at Precision.HIGHEST per k block, block scales applied, summed over k blocks."""
import jax
import jax.numpy as jnp

BLOCK = 128
FP8_MAX = 448.0


def run(x, w, w_scale):
    t, k = x.shape
    n = w.shape[1]
    kb = k // BLOCK
    g = x.astype(jnp.float32).reshape(t, kb, BLOCK)
    ratio = jnp.maximum(jnp.max(jnp.abs(g), axis=-1), 1e-10) / FP8_MAX
    m, e = jnp.frexp(ratio)
    s = jnp.ldexp(jnp.ones_like(ratio), jnp.where(m == 0.5, e - 1, e))             # [t, kb], a power of two
    # e4m3 values are exact in float32, so a float32 dot at HIGHEST precision is exact. Plain bf16 or fp8 dots
    # of these values went wrong inside the jitted graph on TPU (XLA rewrote the conversions), and XLA on CPU
    # does not accumulate an fp8 x fp8 dot in float32. A kernel may use native fp8 dots if it stays correct.
    xq = (g / s[..., None]).astype(jnp.float8_e4m3fn).astype(jnp.float32)
    wf = w.astype(jnp.float32)
    col_scale = jnp.repeat(w_scale, BLOCK, axis=1)[:, :n]                                  # [kb, n]
    out = jnp.zeros((t, n), jnp.float32)
    for b in range(kb):  # one 2-D dot per k block
        part = jnp.dot(xq[:, b], wf[b * BLOCK:(b + 1) * BLOCK], precision=jax.lax.Precision.HIGHEST,
                       preferred_element_type=jnp.float32)
        out = out + part * s[:, b, None] * col_scale[b][None, :]
    return out.astype(jnp.bfloat16)
