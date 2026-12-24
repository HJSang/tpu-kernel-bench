"""Fused LM-head + greedy argmax for TPU (Pallas/Mosaic).

A single Pallas program streams the whole `lm_head` weight matrix out of HBM
exactly once, keeping a running (max logit, token id) in VMEM, so the
[batch, vocab] logit matrix never round-trips through memory.

The weight is consumed in [hidden, vt] column tiles that are prefetched with a
double-buffered async DMA pipeline; the MXU dot, the reduce-max and the
tie-breaking all overlap with the copy of the next tile.  Greedy selection is
exact: maxima are compared in float32 with a strict `>` across tiles (earlier
tiles win) and the smallest in-tile column index is used for exact ties, which
reproduces "lowest token id" semantics.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_BIG = 1 << 20            # sentinel column id, larger than any vocabulary
_ROWS = 8                 # MXU subrow granularity for the batch axis
_VT_MAX = 1024            # widest vocab tile considered
_VT_ALIGN = 128           # tile granularity of the minormost weight axis
_VMEM_BUDGET = 24 << 20   # bytes for the (double buffered) weight tiles


def _tile_vocab(k, v):
  """Vocab tile width: big enough for long DMAs, tail kept tile aligned."""
  vt = _VT_MAX
  while vt > 8 and k * vt * 2 * 2 > _VMEM_BUDGET:
    vt //= 2
  if vt >= v:
    return v
  while vt > 8 and (v % vt) % _VT_ALIGN != 0:
    vt //= 2
  return vt


def _make_kernel(bpad, k, v, vt, npipeline, tiling):
  n_tiles = -(-v // vt)
  masked = v % vt != 0

  def kernel(hidden_ref, w_ref, tok_ref, mx_ref, rmax_ref, rarg_ref):
    h = hidden_ref[...]
    lane = jnp.arange(vt, dtype=jnp.int32)
    rmax_ref[...] = jnp.full((bpad,), -jnp.inf, jnp.float32)
    rarg_ref[...] = jnp.zeros((bpad,), jnp.int32)

    def body(w_tile_ref):
      i = pl.program_id(0)
      logits = jnp.dot(h, w_tile_ref[...], preferred_element_type=jnp.float32)
      if masked:
        logits = jnp.where(((i * vt + lane) < v)[None, :], logits, -jnp.inf)
      tmax = jnp.max(logits, axis=1)
      tidx = jnp.min(
          jnp.where(logits == tmax[:, None], lane[None, :], _BIG), axis=1)
      pmax = rmax_ref[...]
      parg = rarg_ref[...]
      rmax_ref[...] = jnp.maximum(pmax, tmax)
      rarg_ref[...] = jnp.where(tmax > pmax, i * vt + tidx, parg)

    pltpu.emit_pipeline(
        body,
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec(
                (k, vt), lambda i: (0, i),
                pipeline_mode=pl.Buffered(npipeline))
        ],
        tiling=tiling,
    )(w_ref)

    tok_ref[...] = rarg_ref[...]
    mx_ref[...] = rmax_ref[...]

  return kernel


def run(hidden, lm_head):
  b, k = hidden.shape
  v = lm_head.shape[1]
  bpad = -(-b // _ROWS) * _ROWS
  if bpad != b:
    hidden = jnp.concatenate(
        [hidden, jnp.zeros((bpad - b, k), hidden.dtype)], axis=0)

  vt = _tile_vocab(k, v)
  kwargs = {}
  tiling = None
  if jax.default_backend() != "tpu":  # emulated execution on the host
    kwargs["interpret"] = pltpu.InterpretParams()
    # The TC tiling query needs real hardware info; any tiling works for the
    # host interpreter, which ignores layouts.
    tiling = pltpu.Tiling.SPARSE_CORE

  tokens, max_logit = pl.pallas_call(
      _make_kernel(bpad, k, v, vt, 2, tiling),
      grid=(1,),
      in_specs=[
          pl.BlockSpec((bpad, k), lambda i: (0, 0)),
          pl.no_block_spec,
      ],
      out_specs=[
          pl.BlockSpec((bpad,), lambda i: (0,)),
          pl.BlockSpec((bpad,), lambda i: (0,)),
      ],
      out_shape=[
          jax.ShapeDtypeStruct((bpad,), jnp.int32),
          jax.ShapeDtypeStruct((bpad,), jnp.float32),
      ],
      scratch_shapes=[
          pltpu.VMEM((bpad,), jnp.float32),
          pltpu.VMEM((bpad,), jnp.int32),
      ],
      **kwargs,
  )(hidden, lm_head)
  return tokens[:b], max_logit[:b]
