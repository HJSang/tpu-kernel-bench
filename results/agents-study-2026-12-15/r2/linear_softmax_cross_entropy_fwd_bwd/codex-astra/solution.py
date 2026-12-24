"""Sum-reduced linear cross-entropy and its analytic gradients."""

from jax import lax
import jax.numpy as jnp


def run(x, labels, w):
    batch, hidden = x.shape
    vocab = w.shape[1]
    x32 = x.astype(jnp.float32)
    w32 = w.astype(jnp.float32)

    # For a wide projection, put tokens in the lane dimension so the
    # vocabulary reduction works across vectors of independent tokens.
    transposed = batch < vocab
    classes = jnp.arange(vocab, dtype=labels.dtype)
    if transposed:
        logits = w32.T @ x32.T
        target = classes[:, None] == labels
        axis = 0
    else:
        logits = x32 @ w32
        target = labels[:, None] == classes
        axis = 1

    shifted = logits - jnp.max(logits, axis=axis, keepdims=True)
    numer = jnp.exp(shifted)
    denom = jnp.sum(numer, axis=axis, keepdims=True)
    # Exactly one class per token. XLA can reduce the target and the
    # denominator together, without gathering from a log-probability array.
    selected = jnp.sum(jnp.where(target, shifted, 0.0), axis=axis, keepdims=True)
    loss = jnp.sum(jnp.log(denom) - selected)
    grad = numer * jnp.reciprocal(denom) - target
    if transposed:
        grad = grad.T

    # Extra product precision on small projections protects dW against
    # cancellation when the softmax saturates. All dots accumulate in FP32.
    precision = lax.Precision.HIGHEST if hidden <= 256 else lax.Precision.DEFAULT
    dx = jnp.matmul(grad, w32.T, precision=precision)
    dw = jnp.matmul(x32.T, grad, precision=precision)
    return loss, dx.astype(x.dtype), dw.astype(w.dtype)
