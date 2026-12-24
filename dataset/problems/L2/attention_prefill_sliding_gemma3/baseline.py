"""Plain JAX sliding-window GQA attention; lax.map bounds live scores to one batch/head."""
import jax
import jax.numpy as jnp

SCALE = 168 ** -0.5
WINDOW = 1024


def head_attention(q, k, v):
    scores = jnp.dot(q, k.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    scores = (scores * SCALE).astype(jnp.bfloat16)
    positions = jnp.arange(q.shape[0])
    allowed = ((positions[None, :] <= positions[:, None])
               & (positions[None, :] > positions[:, None] - WINDOW))
    scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
    probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
    return jnp.dot(probs, v, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def run(q, k, v):
    batch, tokens, q_heads, head_dim = q.shape
    repeats = q_heads // k.shape[2]
    k = jnp.repeat(k, repeats, axis=2)
    v = jnp.repeat(v, repeats, axis=2)
    q = q.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    k = k.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    v = v.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    out = jax.lax.map(lambda qkv: head_attention(*qkv), (q, k, v))
    return out.reshape(batch, q_heads, tokens, head_dim).transpose(0, 2, 1, 3)
