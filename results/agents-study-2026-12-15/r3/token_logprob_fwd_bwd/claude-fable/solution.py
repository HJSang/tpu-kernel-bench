"""Token log-probability forward + VJP, hand-fused for XLA on TPU.

Three streaming passes over the logits and one write of the gradient:
  1. row max                              (read logits)
  2. row sum of exp(logits - max)         (read logits)
  3. dlogits = onehot*g - (g/sum)*exp(logits - max)   (read logits, write dlogits)
plus an M-element gather of the target logits. No dense one-hot cotangent,
no materialised log-softmax, no scatter.
"""

import jax
import jax.numpy as jnp
from jax import lax


def run(logits, token_ids, dlogprob):
    x = logits
    ids = token_ids.astype(jnp.int32)[:, None]            # [M, 1]
    g = dlogprob.astype(x.dtype)[:, None]                 # [M, 1]

    row_max = jnp.max(x, axis=1, keepdims=True)           # [M, 1]
    row_sum = jnp.sum(jnp.exp(x - row_max), axis=1, keepdims=True)

    # The contract guarantees ids in [0, V): skip the fill-mode bounds checks.
    x_t = jnp.take_along_axis(x, ids, axis=1, mode="promise_in_bounds")  # [M, 1]
    logprob = ((x_t - row_max) - jnp.log(row_sum))[:, 0]

    # Tiny per-row operands of the output pass. The barrier keeps the output
    # pass's exp a separate expression from the reduction's, so the M x V
    # exponentials are recomputed in-stream instead of being written to and
    # re-read from HBM.
    shift, scale = lax.optimization_barrier((row_max, -g / row_sum))

    col = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    dlogits = jnp.where(col == ids, g, jnp.zeros((), x.dtype)) + scale * jnp.exp(x - shift)
    return logprob.astype(jnp.float32), dlogits.astype(x.dtype)
