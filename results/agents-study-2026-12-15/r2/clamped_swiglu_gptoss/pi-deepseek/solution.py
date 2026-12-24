"""Clamped gpt-oss SwiGLU on the interleaved gate/up layout, as a Pallas TPU kernel.

    gate = min(gate_up[..., 0::2], 7)     up = clip(gate_up[..., 1::2], -7, 7)
    out  = (up + 1) * gate * sigmoid(1.702 * gate)

The op is memory bound in principle (~142 MB of traffic for 8192 rows, ~0.05 ms on
v7x) but the plain-JAX baseline is compute bound: it evaluates the sigmoid as
exp + f32 divide on bf16 vectors.  This kernel keeps the whole pipeline in
registers: one contiguous DMA of RB full rows into VMEM, the gate/up
de-interleave done by a reshape + even/odd extraction, bf16 clamps and products
(the rounding the reference asks for), and `lax.logistic`, which Mosaic lowers to
the TPU's single `tpu.logistic` instruction instead of exp+div.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0

_ROWS_PER_BLOCK = 32
_WIDTH = 2880  # output width; the input row is 2 * _WIDTH = 5760


def run(gate_up):
  rows = gate_up.shape[0]
  rb = min(_ROWS_PER_BLOCK, rows) or 1
  grid = ((rows + rb - 1) // rb,)

  def kernel(in_ref, out_ref):
    x = in_ref[...]                                 # (rb, 5760) bf16
    xr = jnp.reshape(x, (rb, _WIDTH, 2))
    gate = jnp.minimum(xr[:, :, 0], LIMIT)           # (rb, 2880) bf16
    up = jnp.clip(xr[:, :, 1], -LIMIT, LIMIT)        # (rb, 2880) bf16
    sig = jax.lax.logistic((gate * ALPHA).astype(jnp.float32)).astype(jnp.bfloat16)
    glu = gate * sig
    out_ref[...] = (up + 1.0) * glu                  # (up + 1) * gate * sigmoid

  interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
  return pl.pallas_call(
      kernel,
      out_shape=jax.ShapeDtypeStruct((rows, _WIDTH), jnp.bfloat16),
      grid=grid,
      in_specs=[pl.BlockSpec((rb, 2 * _WIDTH), lambda i: (i, 0))],
      out_specs=pl.BlockSpec((rb, _WIDTH), lambda i: (i, 0)),
      compiler_params=pltpu.CompilerParams(),
      interpret=interpret,
  )(gate_up)
