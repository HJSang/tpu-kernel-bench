"""Full-precision speculative verification on one TPU TensorCore."""

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


def rms_norm(x, weight):
    variance = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * lax.rsqrt(variance + 1e-5) * weight


def rotary_factors(seq_lens, capacity, rows, dim):
    # Build model constants at trace time. Rounding after sin/cos avoids
    # magnifying frequency rounding errors at large positions.
    freq = 500000.0 ** (-np.arange(dim // 2, dtype=np.float64) * (2.0 / dim))
    angle = np.arange(capacity + rows)[:, None] * freq
    table = np.concatenate((np.cos(angle), np.sin(angle)), axis=-1)
    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]
    factors = jnp.asarray(table, dtype=jnp.float32)[positions]
    return jnp.split(factors[:, :, None, :], 2, axis=-1)


def rotate(x, cos, sin):
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((left * cos - right * sin,
                            right * cos + left * sin), axis=-1)


def mm(x, w):
    return jnp.dot(x, w, precision=lax.Precision.HIGHEST,
                   preferred_element_type=jnp.float32)


def project(x, w, dim):
    # Keep the dense output width through the dot. Otherwise TPU XLA
    # folds the 64-wide head reshape into the dot and transposes W.
    flat = lax.optimization_barrier(mm(x, w))
    return flat.reshape(*x.shape[:2], w.shape[-1] // dim, dim)


def attention(q, k, v, old_k, old_v, prefix_mask, causal_mask):
    batch, rows, heads, dim = q.shape
    kv_heads = k.shape[2]
    grouped = q.reshape(batch, rows, kv_heads, heads // kv_heads, dim)

    def scores(keys, mask):
        dots = jnp.einsum("btkgd,bckd->bkgtc", grouped, keys,
                          precision=lax.Precision.HIGHEST,
                          preferred_element_type=jnp.float32)
        return jnp.where(mask, dots * dim ** -0.5, -jnp.inf)

    def weighted(p, values):
        return jnp.einsum("bkgtc,bckd->btkgd", p, values,
                          precision=lax.Precision.HIGHEST,
                          preferred_element_type=jnp.float32)

    # Leave the long cache dimension aligned for both contractions.
    # The causal block contains the diagonal, so the joint maximum is
    # finite even when the entire prefix is masked.
    prefix = scores(old_k, prefix_mask)
    draft = scores(k, causal_mask)
    peak = jnp.maximum(prefix.max(-1, keepdims=True), draft.max(-1, keepdims=True))
    u, w = jnp.exp(prefix - peak), jnp.exp(draft - peak)
    total = u.sum(-1, keepdims=True) + w.sum(-1, keepdims=True)
    result = weighted(u / total, old_v) + weighted(w / total, v)
    return result.reshape(batch, rows, heads * dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, _, capacity, _, dim = k_cache.shape
    rows = x.shape[1]
    cos, sin = rotary_factors(seq_lens, capacity, rows, dim)
    cached = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    prefix_mask = cached[:, None, None, None, :]
    causal_mask = jnp.tril(jnp.ones((rows, rows), dtype=jnp.bool_))

    h = x.astype(jnp.float32)
    new_k, new_v = [], []
    for i in range(layers):
        a = rms_norm(h, attn_norm[i])
        q = rotate(project(a, wq[i], dim), cos, sin)
        k = rotate(project(a, wk[i], dim), cos, sin).astype(jnp.bfloat16)
        v = project(a, wv[i], dim).astype(jnp.bfloat16)
        new_k.append(k)
        new_v.append(v)

        context = attention(q, k, v, k_cache[i], v_cache[i], prefix_mask, causal_mask)
        h = h + mm(context, wo[i])
        f = rms_norm(h, ffn_norm[i])
        gated = jax.nn.silu(mm(f, w_gate[i])) * mm(f, w_up[i])
        h = h + mm(gated, w_down[i])

    hidden = rms_norm(h, final_norm)
    tokens = jnp.argmax(mm(hidden, lm_head), axis=-1).astype(jnp.int32)
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
