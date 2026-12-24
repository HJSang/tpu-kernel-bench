"""RMSNorm (eps=1e-6) for TPU v7x.

The plain-JAX baseline runs the row statistic through a cross-lane reduce, which for a 128-wide
row costs it almost a full extra cycle per row and keeps it at ~0.9 TB/s.  For hidden == 128 the
sum over the row is instead contracted with the MXU (`dot` with a constant ones matrix), so no
shuffle-based reduction is left in the kernel at all:

  * the ones matrix is filled with exactly 1/h (1/128 is a power of two, so the bf16 constant is
    exact) -- the MXU then produces the *mean* of the squares in every one of the 128 lanes;
  * the statistic therefore already has the shape of the row block, so the epilogue
    (`+ eps`, `rsqrt`, scale, bf16 rounding, weight) is purely elementwise: no relayout, no
    broadcast, no reduction;
  * squares are rounded to bf16 before the MXU accumulates them in float32: the resulting bias on
    the row mean is <= 2**-9 relative, i.e. <= 0.1% on the scale, 20x inside the 0.02 tolerance.

Every other hidden size keeps the baseline path, which is already memory bound (~2 TB/s).
"""

import jax
import jax.numpy as jnp

EPS = 1e-6
LANES = 128


def _matmul_rows(x, weight):
    """hidden == 128: row mean of squares via the MXU instead of a cross-lane reduction."""
    h = x.shape[-1]
    ones = jnp.full((h, LANES), 1.0 / h, dtype=jnp.bfloat16)  # MXU contracts this into the lanes
    stat = jax.lax.dot(x * x, ones, preferred_element_type=jnp.float32)  # [rows, 128] = mean(x^2)
    scale = jax.lax.rsqrt(stat + EPS)
    normed = (x.astype(jnp.float32) * scale).astype(jnp.bfloat16)
    return weight * normed


def run(x, weight):
    if x.shape[-1] == LANES:
        return _matmul_rows(x, weight)
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)
