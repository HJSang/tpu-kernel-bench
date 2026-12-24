"""Linear cross-entropy with an analytic, sum-reduction VJP."""

import jax.numpy as jnp
from jax import lax


def _dot(a, b, a_axis, b_axis):
    return lax.dot_general(
        a, b, (((a_axis,), (b_axis,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def run(x, labels, w):
    logits = _dot(x, w, 1, 0)
    target = labels[:, None] == jnp.arange(w.shape[1], dtype=labels.dtype)

    # Both row reductions can consume the projection directly. Only the
    # exponential needs the full shifted matrix.
    peak = jnp.max(logits, axis=1, keepdims=True)
    selected = jnp.sum(
        lax.select(target, logits, jnp.zeros_like(logits)), axis=1, keepdims=True
    )
    numer = jnp.exp(logits - peak)
    denom = jnp.sum(numer, axis=1, keepdims=True)
    loss = jnp.sum((peak - selected) + jnp.log(denom))

    # Each row has one valid label and unit weight. Share one BF16 operand
    # between the two gradient products, with transpose via contracting axes.
    dz = numer * lax.reciprocal(denom) - target.astype(jnp.float32)
    dz_bf16 = dz.astype(x.dtype)
    dx = _dot(dz_bf16, w, 1, 1)
    dw = _dot(x, dz_bf16, 0, 0)

    if x.shape[0] <= 256:
        # With a single batch tile, a second product is cheap. Recover the
        # rounding residual that large activations can amplify in dW.
        residual = (dz - dz_bf16.astype(jnp.float32)).astype(x.dtype)
        dw = dw + _dot(x, residual, 0, 0)

    return loss, dx.astype(x.dtype), dw.astype(w.dtype)
