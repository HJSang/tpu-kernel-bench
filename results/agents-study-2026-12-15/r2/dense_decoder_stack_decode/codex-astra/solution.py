"""One-token decoder with flat projections and separate current-token attention."""
import jax
import jax.numpy as jnp

BF16 = jnp.bfloat16
F32 = jnp.float32


def _norm(h, scale):
    ms = jnp.mean(h * h, axis=-1, keepdims=True)
    return h * jax.lax.rsqrt(ms + 1e-5) * scale


def _project(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32)


def _heads(x, w, dim):
    # Keep head splitting on the small result. Otherwise XLA can push the
    # reshape into the dot and transpose/repack the entire stack of weights.
    flat = jax.lax.optimization_barrier(_project(x, w))
    return flat.reshape(x.shape[0], -1, dim)


def _rotate(x, cos, sin):
    lo, hi = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)


def _attention(q, k, v, keys, values, visible):
    batch, kv_heads, dim = k.shape
    scale = dim ** -0.5
    q = q.astype(BF16).reshape(batch, kv_heads, -1, dim)

    # Both cache contractions span the original, tile-aligned capacity.
    # For the single new position, widen the rounded bf16 operands for
    # the multiply and reduction so the product isn't rounded to bf16.
    scores = jnp.einsum("bkgd,bckd->bkgc", q, keys, preferred_element_type=F32)
    scores = jnp.where(visible, scores * scale, -jnp.inf)
    current = jnp.sum(q.astype(F32) * k[:, :, None, :].astype(F32), axis=-1) * scale

    # One softmax across both parts. Even an empty cache has a finite max.
    peak = jnp.maximum(jnp.max(scores, axis=-1), current)
    weights = jnp.exp(scores - peak[..., None])
    self_weight = jnp.exp(current - peak)
    inv_sum = jax.lax.reciprocal(jnp.sum(weights, axis=-1) + self_weight)
    p = (weights * inv_sum[..., None]).astype(BF16)
    self_p = (self_weight * inv_sum).astype(BF16)

    out = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32)
    out += self_p[..., None].astype(F32) * v[:, :, None, :].astype(F32)
    return out.reshape(batch, -1)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    layers, _, capacity, _, dim = k_cache.shape
    visible = (jnp.arange(capacity) < seq_lens[:, None])[:, None, None, :]
    freq = 500000.0 ** (-2.0 * jnp.arange(dim // 2, dtype=F32) / dim)
    angle = seq_lens[:, None, None].astype(F32) * freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    h = x.astype(F32)
    new_k, new_v = [], []
    # Static slices let XLA fuse the layer selection into each contraction.
    for i in range(layers):
        a = _norm(h, attn_norm[i])
        q = _rotate(_heads(a, wq[i], dim), cos, sin)
        k = _rotate(_heads(a, wk[i], dim), cos, sin).astype(BF16)
        v = _heads(a, wv[i], dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        attn = _attention(q, k, v, k_cache[i], v_cache[i], visible)
        h = h + _project(attn, wo[i])
        f = _norm(h, ffn_norm[i])
        gated = jax.nn.silu(_project(f, w_gate[i])) * _project(f, w_up[i])
        h = h + _project(gated, w_down[i])

    return _norm(h, final_norm), jnp.stack(new_k), jnp.stack(new_v)
