"""Ragged gather-reduce (MoE output combine) in plain JAX/XLA.

out[t, h] = sum_r mask[t, r] * w[t, r] * x[idx[t, r], h], FP32 accumulation.

One row gather per route gives dense [num_tokens, hidden] BF16 operands in the
same layout as `x`; the widen, weight, mask and sum over routes is then a
single fused elementwise expression, so no [tokens, routes, hidden] FP32
intermediate and no reduction over a middle axis is needed.
"""

import jax.numpy as jnp


def run(x, indices, topk_weights, valid_rows_mask):
    routes_per_token = indices.shape[1]
    weights = topk_weights.astype(jnp.float32)
    acc = None
    for r in range(routes_per_token):
        rows = jnp.take(x, indices[:, r], axis=0, mode="clip")
        term = rows.astype(jnp.float32) * weights[:, r, None]
        # Select on the product, so a masked route contributes exactly zero
        # whatever the gathered row holds.
        term = jnp.where(valid_rows_mask[:, r, None], term, 0.0)
        acc = term if acc is None else acc + term
    return acc.astype(x.dtype)
