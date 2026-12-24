"""Ragged gather-reduce (MoE output combine) as a Pallas TPU kernel.

out[t, h] = sum_r gate[t, r] * x[indices[t, r], h],  gate = weights * mask

Each program owns one block of destination tokens (and one block of the hidden
dimension).  It streams the routed source rows into VMEM with asynchronous row
DMAs, several of them in flight, and accumulates in float32 on the vector unit.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_B = 128  # destination tokens per program
_ACC_BYTES = 1 << 22  # fp32 accumulator budget per program (4 MiB)


def _plan(n_tokens, routes, hidden):
  """Token block, hidden block and pipeline depth, from static shapes only.

  The token block is a multiple of 128 so that one DMA always moves a whole
  source row; the hidden dimension is only split when the float32 accumulator
  would get too large for one program.
  """
  b = _B
  hb = hidden
  while b * hb * 4 > _ACC_BYTES and hb % 256 == 0:
    hb //= 2
  bufs = max(2, min(4, _ACC_BYTES // (b * hb * 2)))
  return b, hb, min(bufs, routes)


def _make_kernel(b, hb, routes, bufs):
  def kernel(x_ref, idx_ref, gate_ref, o_ref, buf_ref, sem_ref):
    h0 = pl.program_id(1) * hb

    def issue(k):
      slot = k % bufs
      descs = []
      for i in range(b):
        desc = pltpu.make_async_copy(
            x_ref.at[idx_ref[i, k], pl.ds(h0, hb)],
            buf_ref.at[slot, i],
            sem_ref.at[slot],
        )
        desc.start()
        descs.append(desc)
      return descs

    acc = jnp.zeros((b, hb), jnp.float32)
    pending = [issue(k) for k in range(min(bufs, routes))]
    for k in range(routes):
      for desc in pending[k % bufs]:
        desc.wait()
      if k + bufs < routes:
        pending[k % bufs] = issue(k + bufs)
      tile = buf_ref[k % bufs].astype(jnp.float32)
      acc = acc + tile * gate_ref[k, :][:, None]
    o_ref[...] = acc.astype(o_ref.dtype)

  return kernel


def run(x, indices, topk_weights, valid_rows_mask):
  n_tokens, routes = indices.shape
  hidden = x.shape[1]
  b, hb, bufs = _plan(n_tokens, routes, hidden)
  tpad = -(-n_tokens // b) * b

  gate = topk_weights.astype(jnp.float32) * valid_rows_mask.astype(jnp.float32)
  idx = indices.astype(jnp.int32)
  if tpad != n_tokens:
    pad = ((0, tpad - n_tokens), (0, 0))
    idx = jnp.pad(idx, pad)
    gate = jnp.pad(gate, pad)
  gate_t = jnp.transpose(gate)

  grid = (tpad // b, hidden // hb)
  kwargs = {}
  if jax.default_backend() != "tpu":
    kwargs["interpret"] = pltpu.InterpretParams()
  out = pl.pallas_call(
      _make_kernel(b, hb, routes, bufs),
      grid=grid,
      in_specs=[
          pl.BlockSpec(memory_space=pl.ANY),
          pl.BlockSpec((b, routes), lambda i, j: (i, 0)),
          pl.BlockSpec((routes, b), lambda i, j: (0, i)),
      ],
      out_specs=pl.BlockSpec((b, hb), lambda i, j: (i, j)),
      out_shape=jax.ShapeDtypeStruct((tpad, hidden), x.dtype),
      scratch_shapes=[
          pltpu.VMEM((bufs, b, hb), jnp.bfloat16),
          pltpu.SemaphoreType.DMA((bufs,)),
      ],
      name="ragged_gather_reduce",
      **kwargs,
  )(x, idx, gate_t)
  if tpad != n_tokens:
    out = out[:n_tokens]
  return out
