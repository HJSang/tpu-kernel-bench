"""Plain-XLA biased sigmoid router with an explicit stable-sort tie rule."""

import jax
import jax.numpy as jnp

EPS = 1e-20
ROUTED_SCALE = 2.5


def _top_k(experts):
    if experts == 896:
        return 16
    if experts == 288:
        return 8
    raise ValueError(f"unsupported static expert count: {experts}")


def run(logits, bias):
    scores = jax.nn.sigmoid(logits.astype(jnp.float32))
    scores = scores.astype(logits.dtype).astype(jnp.float32)
    choice = scores + bias[None, :].astype(jnp.float32)
    k = _top_k(logits.shape[1])
    ids = jnp.argsort(-choice, axis=-1, stable=True)[:, :k].astype(jnp.int32)
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    weights = weights / (weights.sum(axis=-1, keepdims=True) + EPS)
    return (weights * ROUTED_SCALE).astype(jnp.float32), ids
