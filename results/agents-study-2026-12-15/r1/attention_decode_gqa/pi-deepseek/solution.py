"""Grouped-query decode attention over a contiguous KV cache.

One fused, fully vectorised grouped-query attention: the whole batch and every
query head are processed in a single pair of batched bf16 matmuls on the
natural (untouched) cache layout, so each cache element is read once and no
per-request / per-head serialisation (the baseline's jax.lax.map) is needed.
"""
import jax
import jax.numpy as jnp

SCALE = 128.0 ** -0.5
MASK = -1e30


def _one(q, k_cache, v_cache, seq_lens):
    b, h, d = q.shape
    capacity = k_cache.shape[1]
    kvh = k_cache.shape[2]
    g = h // kvh

    qg = q.reshape(b, kvh, g, d)  # query head -> (kv head, position in group)
    valid = jnp.arange(capacity)[None, :] < seq_lens[:, None]  # [b, capacity]

    # scores[b, kv, i, t] = q[b, kv, i, :] . k[b, t, kv, :], float32 accumulation
    s = jnp.einsum("bgid,btgd->bgit", qg, k_cache, preferred_element_type=jnp.float32)
    s = (s.astype(jnp.bfloat16) * SCALE).astype(jnp.float32)  # bf16 scaled scores
    s = jnp.where(valid[:, None, None, :], s, MASK)  # never look past seq_lens

    m = jnp.max(s, axis=-1, keepdims=True)
    e = jnp.exp(s - m)
    l = jnp.sum(e, axis=-1, keepdims=True)
    l = jnp.where(l > 0.0, l, 1.0)  # an empty row stays finite (0), never 0/0
    p = (e / l).astype(jnp.bfloat16)  # bf16 probabilities

    o = jnp.einsum("bgit,btgd->bgid", p, v_cache, preferred_element_type=jnp.float32)
    return o.astype(jnp.bfloat16).reshape(b, h, d)


def run(q, k_cache, v_cache, seq_lens):
    return _one(q, k_cache, v_cache, seq_lens)
