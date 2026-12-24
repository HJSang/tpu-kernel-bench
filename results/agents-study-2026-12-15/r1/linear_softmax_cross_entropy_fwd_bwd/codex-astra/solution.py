"""Sum-reduced linear cross-entropy and its analytic gradients."""

import jax.numpy as jnp
from jax import lax


def run(x, labels, w):
    logits = jnp.dot(x, w, preferred_element_type=jnp.float32)
    shifted = logits - jnp.max(logits, axis=1, keepdims=True)
    numer = jnp.exp(shifted)
    denom = jnp.sum(numer, axis=1, keepdims=True)

    # Up to 8 MiB of exponentials fit comfortably alongside the operands in
    # VMEM. Keep them with the reduction to avoid repeating exp in both dots.
    # For larger projections allow XLA to fuse recomputation into each dot.
    if numer.size <= 2**21:
        numer, denom = lax.optimization_barrier((numer, denom))

    # Reduce the selected logit alongside the normalizer. This avoids
    # materializing log-probabilities and gathering one element per row.
    target = labels[:, None] == jnp.arange(w.shape[1])[None, :]
    selected = jnp.sum(jnp.where(target, shifted, 0.0), axis=1, keepdims=True)
    loss = jnp.sum(jnp.log(denom) - selected, dtype=jnp.float32)

    # The VJP for sum reduction has unit upstream gradient on every row.
    dz = numer * lax.reciprocal(denom) - target
    dx = jnp.dot(dz, w.T, preferred_element_type=jnp.float32)
    dw = jnp.dot(x.T, dz, preferred_element_type=jnp.float32)
    return loss, dx.astype(x.dtype), dw.astype(w.dtype)
