"""Ragged gather-reduce (MoE output combine) with minimal HBM traffic.

The baseline materialises ``x[indices]`` and then converts the whole
``[tokens, routes, hidden]`` block to float32 before reducing it, so it streams
several copies of that block through HBM.  A gather cannot be fused into its
consumer on TPU, so the minimum is one bf16 write plus one bf16 read of the
gathered rows.  Here every route is gathered on its own as ``[tokens, hidden]``
and the per-token weighted accumulation is a pure elementwise chain in float32,
which XLA always fuses into a single kernel: no float32 ``[T, R, H]``
intermediate exists at all, and the mask / weight are folded into a small
``[tokens, routes]`` float32 factor before the gather so the accumulation has
no per-element select.
"""

import jax
import jax.numpy as jnp
from jax import lax

_GATHER_DN = lax.GatherDimensionNumbers(
    offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)
)


def _gather_rows(x, idx):
  """Gather rows of ``x`` ([num_rows, hidden]) at ``idx`` ([tokens]) -> [tokens, hidden]."""
  return lax.gather(
      x,
      idx[:, None],
      dimension_numbers=_GATHER_DN,
      slice_sizes=(1, x.shape[1]),
      mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
  )


def run(x, indices, topk_weights, valid_rows_mask):
  num_tokens, routes_per_token = indices.shape
  del num_tokens
  # Masked routes contribute exactly zero: fold mask and weight together (exact
  # in float32), so the hot loop is gather -> fma only.
  w = topk_weights.astype(jnp.float32) * valid_rows_mask.astype(jnp.float32)
  acc = None
  for r in range(routes_per_token):
    term = _gather_rows(x, indices[:, r]).astype(jnp.float32) * w[:, r][:, None]
    acc = term if acc is None else acc + term
  if acc is None:  # no routes at all: an all-zero output
    acc = jnp.zeros(indices.shape[:1] + x.shape[1:], jnp.float32)
  return acc.astype(x.dtype)
