"""Plain-XLA log-softmax, target gather, and automatic VJP."""

import jax
import jax.numpy as jnp


def _forward(logits, token_ids):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return jnp.take_along_axis(log_probs, token_ids[:, None], axis=1)[:, 0]


def run(logits, token_ids, dlogprob):
    logprob, pullback = jax.vjp(lambda x: _forward(x, token_ids), logits)
    (dlogits,) = pullback(dlogprob)
    return logprob.astype(jnp.float32), dlogits.astype(logits.dtype)
