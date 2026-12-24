"""Plain JAX eager GQA; sequential head maps avoid materializing every head's scores."""
import jax
import jax.numpy as jnp

SCALE = 128.0 ** -0.5


def run(q, k, v):
    qt = jnp.transpose(q, (2, 0, 1, 3))
    kt = jnp.transpose(k, (2, 0, 1, 3))
    vt = jnp.transpose(v, (2, 0, 1, 3))
    groups = q.shape[2] // k.shape[2]
    tokens = q.shape[1]
    allowed = jnp.arange(tokens)[:, None] >= jnp.arange(tokens)[None, :]

    def one_head(h):
        kh, vh = kt[h // groups], vt[h // groups]
        scores = jnp.einsum("btd,bsd->bts", qt[h], kh, preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    out = jax.lax.map(one_head, jnp.arange(q.shape[2]))
    return jnp.transpose(out, (1, 2, 0, 3))
