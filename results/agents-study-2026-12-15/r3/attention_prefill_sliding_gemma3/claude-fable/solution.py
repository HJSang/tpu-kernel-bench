"""Banded sliding-window GQA attention in plain JAX (XLA).

Queries are cut into blocks of BQ rows; block n only needs the key slab
[n*BQ - 1024, n*BQ + BQ), so each query row scores 1024 + BQ keys instead of
all `tokens` keys.  The two query heads of a KV head are stacked as rows of the
same matmul, so K and V are never repeated.
"""
import jax
import jax.numpy as jnp

SCALE = 168 ** -0.5
WINDOW = 1024
BQ = 256  # query rows per block; divides WINDOW


def run(q, k, v):
    batch, tokens, q_heads, head_dim = q.shape
    kv_heads = k.shape[2]
    rep = q_heads // kv_heads
    bq = BQ
    nb = -(-tokens // bq)
    tp = nb * bq
    lead = WINDOW // bq  # key blocks in front of the query block
    kw = WINDOW + bq  # keys per slab
    g = batch * kv_heads

    # q -> [g, nb, rep * bq, d]: the rep query heads of one KV head are stacked as rows.
    if tp != tokens:
        q = jnp.pad(q, ((0, 0), (0, tp - tokens), (0, 0), (0, 0)))
    qb = q.reshape(batch, nb, bq, kv_heads, rep, head_dim)
    qb = qb.transpose(0, 3, 1, 4, 2, 5).reshape(g, nb, rep * bq, head_dim)

    def slabs(x):
        # [batch, tokens, kv, d] -> [g, nb, kw, d]; slab n holds keys n*bq - WINDOW .. n*bq + bq - 1.
        x = x.transpose(0, 2, 1, 3).reshape(g, tokens, head_dim)
        x = jnp.pad(x, ((0, 0), (WINDOW, tp - tokens), (0, 0)))
        x = x.reshape(g, nb + lead, bq, head_dim)
        return jnp.concatenate([x[:, j:j + nb] for j in range(lead + 1)], axis=2)

    ks = slabs(k)
    vs = slabs(v)

    scores = jnp.einsum("gnid,gnjd->gnij", qb, ks, preferred_element_type=jnp.float32)
    scores = scores.astype(jnp.bfloat16)
    scores = (scores.astype(jnp.float32) * jnp.float32(SCALE)).astype(jnp.bfloat16)
    scores = scores.reshape(g, nb, rep, bq, kw)

    # Slab column c is key n*bq - WINDOW + c; query row a is position n*bq + a.
    c = jnp.arange(kw, dtype=jnp.int32)[None, None, :]
    a = jnp.arange(bq, dtype=jnp.int32)[None, :, None]
    n = jnp.arange(nb, dtype=jnp.int32)[:, None, None]
    allowed = (c > a) & (c <= a + WINDOW) & (c >= WINDOW - n * bq)  # [nb, bq, kw]
    scores = jnp.where(allowed[:, None], scores, jnp.finfo(jnp.bfloat16).min)

    probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    probs = probs.reshape(g, nb, rep * bq, kw)
    out = jnp.einsum("gnij,gnjd->gnid", probs, vs, preferred_element_type=jnp.float32)
    out = out.astype(jnp.bfloat16)

    out = out.reshape(batch, kv_heads, nb, rep, bq, head_dim).transpose(0, 2, 4, 1, 3, 5)
    out = out.reshape(batch, tp, q_heads, head_dim)
    if tp != tokens:
        out = out[:, :tokens]
    return out
