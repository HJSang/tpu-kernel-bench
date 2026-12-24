"""Ragged gather-reduce (MoE combine) fully fused into one XLA fusion per call.

The plain-JAX baseline materializes the gathered tensor and an fp32 copy of it
in HBM.  Here the route loop is unrolled so the whole expression becomes a
single elementwise tree rooted at the fp32->bf16 convert; XLA fuses every
route's gather, the weight multiply and the fp32 accumulate into one kernel, so
the only HBM traffic is the gathered bf16 source rows plus the output.
"""

import jax.numpy as jnp


def run(x, indices, topk_weights, valid_rows_mask):
    routes_per_token = indices.shape[1]

    # Masked routes contribute exactly zero: fold the mask into the fp32 weight.
    weights = jnp.where(valid_rows_mask, topk_weights.astype(jnp.float32), 0.0)

    acc = None
    for r in range(routes_per_token):
        gathered = x[indices[:, r]].astype(jnp.float32)
        term = gathered * weights[:, r][:, None]
        acc = term if acc is None else acc + term
    return acc.astype(x.dtype)
