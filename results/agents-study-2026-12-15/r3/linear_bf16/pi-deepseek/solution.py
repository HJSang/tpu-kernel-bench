"""Bias-free bf16 linear with float32 accumulation.

Skinny (decode) shapes are memory bound: the whole cost is streaming the weight
matrix once out of HBM.  For those we emit a Pallas kernel whose single program
walks K in one pipelined, fully contiguous weight stream (a weight tile is a
K-slab of whole `out` rows, so each DMA is a contiguous block) and keeps the
output block resident in VMEM until the reduction finishes.  Every other shape
keeps XLA's dot, which is already near the compute roofline.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _gemm_kernel(k_steps):
  """acc = sum_k x[:, k] @ w[k, :]; the output block is written once, at the end."""

  def kernel(x_ref, w_ref, o_ref, acc_ref):
    k = pl.program_id(1)

    @pl.when(k == 0)
    def _zero():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] = acc_ref[...] + jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    )

    @pl.when(k == k_steps - 1)
    def _emit():
      o_ref[...] = acc_ref[...].astype(o_ref.dtype)

  return kernel


def _interpret():
  return pltpu.InterpretParams() if jax.default_backend() != "tpu" else None


@functools.partial(jax.jit, static_argnums=(2, 3, 4))
def _streaming_matmul(x, w, block_m, block_n, block_k):
  m = x.shape[0]
  k = x.shape[1]
  n = w.shape[1]
  k_steps = k // block_k
  return pl.pallas_call(
      _gemm_kernel(k_steps),
      out_shape=jax.ShapeDtypeStruct((m, n), jnp.bfloat16),
      grid_spec=pltpu.PrefetchScalarGridSpec(
          num_scalar_prefetch=0,
          in_specs=[
              pl.BlockSpec((block_m, block_k), lambda i, j: (0, j)),
              pl.BlockSpec((block_k, block_n), lambda i, j: (j, i)),
          ],
          out_specs=pl.BlockSpec((block_m, block_n), lambda i, j: (i, 0)),
          grid=(n // block_n, k_steps),
          scratch_shapes=[pltpu.VMEM((block_m, block_n), jnp.float32)],
      ),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary")),
      interpret=_interpret(),
  )(x, w)


def _plan(m, k, n):
  """(block_m, block_n, block_k) for the streaming kernel, or None for XLA's dot.

  Only skinny shapes (m <= 128) whose dims tile exactly take it: one output
  block per program keeps the weight stream contiguous and the accumulator
  (block_n * 4 bytes per row) inside the small default VMEM budget.
  """
  if m > 128 or m % 8 or k % 256 or n % 1024:
    return None
  if n % 4096 == 0:
    block_n = 4096
  elif n % 2048 == 0:
    block_n = 2048
  else:
    block_n = 1024
  return m, block_n, 256


def run(x, w):
  if x.dtype == jnp.bfloat16 and w.dtype == jnp.bfloat16:
    plan = _plan(x.shape[0], x.shape[1], w.shape[1])
    if plan is not None:
      return _streaming_matmul(x, w, *plan)
  return jnp.dot(x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
