"""Stronger XLA baseline: row-chunked projection, softmax, and analytic VJP."""

import jax
from jax import lax
import jax.numpy as jnp

BLOCK_ROWS = 128


def _forward_and_vjp(x, labels, w):
    x = x.astype(jnp.float32)
    w = w.astype(jnp.float32)
    batch, hidden = x.shape
    vocab = w.shape[1]
    padded_batch = ((batch + BLOCK_ROWS - 1) // BLOCK_ROWS) * BLOCK_ROWS
    padding = padded_batch - batch
    xs = jnp.pad(x, ((0, padding), (0, 0))).reshape(-1, BLOCK_ROWS, hidden)
    label_blocks = jnp.pad(labels, (0, padding)).reshape(-1, BLOCK_ROWS)
    mask_blocks = (jnp.arange(padded_batch) < batch).reshape(-1, BLOCK_ROWS)

    def block(carry, inputs):
        dw, loss = carry
        xb, labels_b, mask_b = inputs
        logits = xb @ w
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        target = jnp.take_along_axis(log_probs, labels_b[:, None], axis=1)
        probs = jnp.exp(log_probs)
        probs = probs.at[jnp.arange(BLOCK_ROWS), labels_b].add(-1.0)
        probs = probs * mask_b[:, None]
        dx = probs @ w.T
        dw = dw + xb.T @ probs
        loss = loss - jnp.sum(target[:, 0] * mask_b, dtype=jnp.float32)
        return (dw, loss), dx

    init = (jnp.zeros((hidden, vocab), jnp.float32), jnp.float32(0.0))
    (dw, loss), dx = lax.scan(block, init, (xs, label_blocks, mask_blocks))
    return loss, dx.reshape(padded_batch, hidden)[:batch], dw


_FORWARD_AND_VJP = jax.jit(_forward_and_vjp)


def run(x, labels, w):
    loss, dx, dw = _FORWARD_AND_VJP(x, labels, w)
    return loss.astype(jnp.float32), dx.astype(x.dtype), dw.astype(w.dtype)
