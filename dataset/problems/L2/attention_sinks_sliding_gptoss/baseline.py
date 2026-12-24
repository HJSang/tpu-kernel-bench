"""Plain JAX blocked sliding-window attention; no materialized full score matrix."""
import jax
import jax.numpy as jnp
import numpy as np

WINDOW = 128
SCALE = np.float32(0.125)


def run(q, k, v, sinks):
    batch, tokens, heads, _ = q.shape
    group = heads // k.shape[2]
    blocks = []
    for q0 in range(0, tokens, 128):
        q1 = min(q0 + 128, tokens)
        k0 = max(0, q0 - WINDOW + 1)
        qb = q[:, q0:q1].transpose(0, 2, 1, 3)
        kb = jnp.repeat(k[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        vb = jnp.repeat(v[:, k0:q1], group, axis=2).transpose(0, 2, 1, 3)
        scores = jnp.matmul(qb, kb.swapaxes(-1, -2),
                         preferred_element_type=jnp.float32).astype(jnp.bfloat16) * SCALE
        qi, ki = jnp.arange(q0, q1)[:, None], jnp.arange(k0, q1)[None, :]
        allowed = (ki <= qi) & (ki > qi - WINDOW)
        scores = jnp.where(allowed[None, None], scores, jnp.finfo(jnp.bfloat16).min)
        sink = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None], (batch, heads, q1 - q0, 1))
        logits = jnp.concatenate((scores.astype(jnp.float32), sink), axis=-1)
        probs = jax.nn.softmax(logits, axis=-1)[..., :-1].astype(jnp.bfloat16)
        ob = jnp.matmul(probs, vb, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        blocks.append(ob.transpose(0, 2, 1, 3))
    return jnp.concatenate(blocks, axis=1)
