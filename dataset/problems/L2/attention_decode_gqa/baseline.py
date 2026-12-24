"""Plain JAX decode GQA; sequential request/head maps bound cache-score temporaries."""
import jax
import jax.numpy as jnp

SCALE = 128.0 ** -0.5


def run(q, k_cache, v_cache, seq_lens):
    groups = q.shape[1] // k_cache.shape[2]

    def one_request(args):
        qb, kb, vb, length = args
        valid = jnp.arange(kb.shape[0]) < length

        def one_head(h):
            kh, vh = kb[:, h // groups, :], vb[:, h // groups, :]
            scores = jnp.dot(qb[h], kh.T, preferred_element_type=jnp.float32)
            scores = scores.astype(jnp.bfloat16) * SCALE
            scores = jnp.where(valid, scores, jnp.finfo(jnp.bfloat16).min)
            p = jax.nn.softmax(scores.astype(jnp.float32)).astype(jnp.bfloat16)
            return jnp.dot(p, vh, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

        return jax.lax.map(one_head, jnp.arange(q.shape[1]))

    return jax.lax.map(one_request, (q, k_cache, v_cache, seq_lens))
