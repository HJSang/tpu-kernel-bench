"""XLA-jitted JAX with a materialized [B,V] logit tensor."""

import jax
import jax.numpy as jnp


def _forward(x, labels, w):
    logits = jnp.asarray(x, dtype=jnp.float32) @ jnp.asarray(w, dtype=jnp.float32)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    target = jnp.take_along_axis(log_probs, labels[:, None], axis=1)
    return -jnp.sum(target, dtype=jnp.float32)


_LOSS_AND_GRAD = jax.jit(jax.value_and_grad(_forward, argnums=(0, 2)))


def run(x, labels, w):
    loss, (dx, dw) = _LOSS_AND_GRAD(x, labels, w)
    return loss.astype(jnp.float32), dx.astype(x.dtype), dw.astype(w.dtype)
