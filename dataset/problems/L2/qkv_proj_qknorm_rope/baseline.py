"""Plain JAX Qwen3 attention input path with float32 matmul accumulation and HF rounding points."""
import jax
import jax.numpy as jnp

EPS = 1e-6
THETA = 1000000.0


def mm(x, w):
    return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def apply_rope(x, cos, sin):
    dim = x.shape[-1]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def run(x, wq, wk, wv, q_norm, k_norm, positions):
    tokens, dim = x.shape[0], q_norm.shape[0]
    q = rmsnorm(mm(x, wq).reshape(tokens, -1, dim), q_norm)
    k = rmsnorm(mm(x, wk).reshape(tokens, -1, dim), k_norm)
    v = mm(x, wv).reshape(tokens, -1, dim)
    inv_freq = 1.0 / (THETA ** (jnp.arange(0, dim, 2, dtype=jnp.float32) / dim))
    freqs = positions.astype(jnp.float32)[:, None] * inv_freq
    angles = jnp.concatenate([freqs, freqs], axis=-1)
    cos, sin = jnp.cos(angles).astype(jnp.bfloat16), jnp.sin(angles).astype(jnp.bfloat16)
    return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v
