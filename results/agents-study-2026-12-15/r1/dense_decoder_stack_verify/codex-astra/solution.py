"""Unrolled speculative verification with flat projections and grouped attention."""

import jax
import jax.numpy as jnp


F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST


def _norm(x, scale):
    mean_square = jnp.mean(x * x, axis=-1, keepdims=True)
    return x * jax.lax.rsqrt(mean_square + 1e-5) * scale


def _linear(x, weight):
    return jnp.dot(x, weight, precision=HIGHEST, preferred_element_type=F32)


def _project_heads(x, weight, dim):
    # Keep the head reshape out of the dot. Otherwise TPU XLA can move it
    # into the RHS, extracting and transposing the large weight matrices.
    flat = jax.lax.optimization_barrier(_linear(x, weight))
    return flat.reshape(*x.shape[:-1], weight.shape[-1] // dim, dim)


def _rotate(x, cos, sin):
    half = x.shape[-1] // 2
    lo, hi = x[..., :half], x[..., half:]
    return jnp.concatenate((lo * cos - hi * sin, hi * cos + lo * sin), axis=-1)


def _scores(q, k):
    return jnp.einsum("btkgd,bckd->bkgtc", q, k, precision=HIGHEST,
                      preferred_element_type=F32)


def _weighted_sum(p, v):
    return jnp.einsum("bkgtc,bckd->btkgd", p, v, precision=HIGHEST,
                      preferred_element_type=F32)


def _attention(q, k, v, past_k, past_v, mask):
    batch, rows, heads, dim = q.shape
    kv_heads = k.shape[2]
    q = q.reshape(batch, rows, kv_heads, heads // kv_heads, dim)

    # For one tile of queries, use just two contractions. At larger
    # batches, keep the cache reads in the dots and join only the scores.
    split = batch * rows > 8
    if split:
        scores = jnp.concatenate((_scores(q, past_k), _scores(q, k)), axis=-1)
    else:
        scores = _scores(q, jnp.concatenate((past_k, k), axis=1))

    p = jax.nn.softmax(jnp.where(mask, scores * dim ** -0.5, -jnp.inf), axis=-1)
    if split:
        c = past_v.shape[1]
        out = _weighted_sum(p[..., :c], past_v) + _weighted_sum(p[..., c:], v)
    else:
        out = _weighted_sum(p, jnp.concatenate((past_v, v), axis=1))
    return out.reshape(batch, rows, heads * dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, final_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down, lm_head):
    layers, batch, capacity, _, dim = k_cache.shape
    rows = x.shape[1]
    positions = seq_lens[:, None] + jnp.arange(rows)[None, :]
    inv_freq = 500000.0 ** (-jnp.arange(dim // 2, dtype=F32) * 2.0 / dim)
    angle = positions[..., None, None].astype(F32) * inv_freq
    cos, sin = jnp.cos(angle), jnp.sin(angle)

    cached = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    causal = jnp.tril(jnp.ones((rows, rows), dtype=bool))
    mask = jnp.concatenate((
        jnp.broadcast_to(cached[:, None, :], (batch, rows, capacity)),
        jnp.broadcast_to(causal, (batch, rows, rows)),
    ), axis=-1)[:, None, None]

    h = x.astype(F32)
    new_k, new_v = [], []
    for i in range(layers):
        a = _norm(h, attn_norm[i])
        q = _rotate(_project_heads(a, wq[i], dim), cos, sin)
        k = _rotate(_project_heads(a, wk[i], dim), cos, sin).astype(BF16)
        v = _project_heads(a, wv[i], dim).astype(BF16)
        new_k.append(k)
        new_v.append(v)

        context = _attention(q, k, v, k_cache[i], v_cache[i], mask)
        h = h + _linear(context, wo[i])
        f = _norm(h, ffn_norm[i])
        gated = jax.nn.silu(_linear(f, w_gate[i])) * _linear(f, w_up[i])
        h = h + _linear(gated, w_down[i])

    hidden = _norm(h, final_norm)
    tokens = jnp.argmax(_linear(hidden, lm_head), axis=-1).astype(jnp.int32)
    return hidden, tokens, jnp.stack(new_k), jnp.stack(new_v)
