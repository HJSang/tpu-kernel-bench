"""Causal GQA prefill attention: XLA path that skips the masked upper triangle.

The baseline scores every query against every key and then masks half of them. Here the token
axis is cut into query chunks; chunk [s, e) only needs keys [0, e), so the score matmul, the
softmax and the p @ v matmul run on (n + 1) / (2 n) of the baseline's elements. The query heads
that share a KV head are stacked into one matmul against that KV head (no K/V duplication), and
all (batch, kv head) pairs go through one batched op per chunk instead of a 32-step head loop.
The per-element math and rounding points are the contract's (bf16 scores, bf16 scale, float32
softmax, bf16 probabilities, float32-accumulated p @ v).
"""
import jax
import jax.numpy as jnp

SCALE = 128.0 ** -0.5

_CHUNK = 512  # query rows per chunk
_MAX_CHUNKS = 16


def _bounds(tokens):
    n = max(1, min(_MAX_CHUNKS, tokens // _CHUNK))
    return [(i * tokens // n, (i + 1) * tokens // n) for i in range(n)]


def run(q, k, v):
    batch, tokens, q_heads, dim = q.shape
    kv_heads = k.shape[2]
    groups = q_heads // kv_heads
    nb = batch * kv_heads

    # [batch*kv, groups, tokens, dim]: the query heads of one KV head are adjacent
    qt = jnp.transpose(q.reshape(batch, tokens, kv_heads, groups, dim), (0, 2, 3, 1, 4))
    qt = qt.reshape(nb, groups, tokens, dim)
    kt = jnp.transpose(k, (0, 2, 1, 3)).reshape(nb, tokens, dim)
    vt = jnp.transpose(v, (0, 2, 1, 3)).reshape(nb, tokens, dim)
    neg = jnp.finfo(jnp.bfloat16).min

    outs = []
    for s, e in _bounds(tokens):
        rows = e - s
        qc = qt[:, :, s:e, :].reshape(nb, groups * rows, dim)
        kc = kt[:, :e, :]
        vc = vt[:, :e, :]
        scores = jnp.einsum("btd,bsd->bts", qc, kc, preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        query_pos = jnp.tile(jnp.arange(s, e), groups)
        allowed = query_pos[:, None] >= jnp.arange(e)[None, :]
        scores = jnp.where(allowed, scores, neg)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        o = jnp.einsum("bts,bsd->btd", p, vc, preferred_element_type=jnp.float32)
        outs.append(o.astype(jnp.bfloat16).reshape(nb, groups, rows, dim))

    out = outs[0] if len(outs) == 1 else jnp.concatenate(outs, axis=2)
    out = out.reshape(batch, kv_heads, groups, tokens, dim)
    return jnp.transpose(out, (0, 3, 1, 2, 4)).reshape(batch, tokens, q_heads, dim)
