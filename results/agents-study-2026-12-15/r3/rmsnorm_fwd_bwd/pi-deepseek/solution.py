"""Fused RMSNorm forward + VJP (Qwen3-4B, hidden 2560) as one Pallas TPU kernel.

A single streaming pass: read x and dy once, write y and dx once, and emit per-block partial
dweight sums that are reduced afterwards. Statistics and gradients are float32 (like the baseline);
y keeps the HF rounding points, bf16(weight * bf16(x*r)).
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
INTERPRET = jax.default_backend() != "tpu"


def _make_kernel(hidden, block_rows, rows, ragged):
  inv_h = 1.0 / hidden

  def kernel(x_ref, dy_ref, w_ref, y_ref, dx_ref, dw_ref):
    w_bf = w_ref[...]
    xf = x_ref[...].astype(jnp.float32)
    dyf = dy_ref[...].astype(jnp.float32)
    if ragged:  # zero the rows of the partial trailing block, they are dropped on store
      keep = (pl.program_id(0) * block_rows + jnp.arange(block_rows))[:, None] < rows
      xf = jnp.where(keep, xf, 0.0)
      dyf = jnp.where(keep, dyf, 0.0)
    w = w_bf.astype(jnp.float32)
    r = jax.lax.rsqrt(jnp.sum(xf * xf, axis=-1) * inv_h + EPS)[:, None]
    normed = xf * r
    # y = bf16(weight * bf16(normed)); a bf16 multiply rounds the exact product once.
    y_ref[...] = normed.astype(jnp.bfloat16) * w_bf
    p = dyf * normed
    dw_ref[...] = jnp.sum(p, axis=0)[None, None, :]
    g = dyf * w
    # T = sum_h(g*x);  dx = r*(g - normed*(r*r*T/H))
    c = (jnp.sum(g * xf, axis=-1) * (r[:, 0] * r[:, 0]) * inv_h)[:, None]
    dx_ref[...] = (r * g - c * normed).astype(jnp.bfloat16)

  return kernel


def run(x, weight, dy):
  rows, hidden = x.shape
  block_rows = 64
  nblocks = -(-rows // block_rows)
  row_in = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0),
                        pipeline_mode=pl.Buffered(2))
  row_out = pl.BlockSpec((block_rows, hidden), lambda i: (i, 0))
  w_spec = pl.BlockSpec((hidden,), lambda i: (0,))
  # (nblocks, 1, hidden) so that a one-row block is a legal TPU block shape.
  dw_spec = pl.BlockSpec((1, 1, hidden), lambda i: (i, 0, 0))
  kwargs = {}
  if INTERPRET:
    kwargs["interpret"] = pltpu.InterpretParams()
  y, dx, dws = pl.pallas_call(
      _make_kernel(hidden, block_rows, rows, rows % block_rows != 0),
      grid=(nblocks,),
      in_specs=(row_in, row_in, w_spec),
      out_specs=(row_out, row_out, dw_spec),
      out_shape=(
          jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
          jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
          jax.ShapeDtypeStruct((nblocks, 1, hidden), jnp.float32),
      ),
      **kwargs,
  )(x, dy, weight)
  return y, dx, jnp.sum(dws, axis=0)[0]
