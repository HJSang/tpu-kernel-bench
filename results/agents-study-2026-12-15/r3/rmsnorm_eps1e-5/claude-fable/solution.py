"""RMSNorm (HF LlamaRMSNorm, eps 1e-5) for TPU v7x.

Large inputs: a single-pass Pallas kernel. Each grid step DMAs a block of whole rows into VMEM,
computes the float32 row statistics and the scaled bf16 output from that one copy, and writes the
block out. Plain XLA reads x from HBM twice (reduce, then scale); this reads it once.

Small inputs (decode, odd shapes): the baseline's XLA program, unchanged.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5

_LANES = 128        # lanes per vector register
_CHUNK = 16         # rows of one packed bf16 vector register
_BLOCK_ROWS = 512   # rows per grid step: 4 MiB of bf16 at hidden 4096
_MIN_ROWS = 2048    # below this the XLA program is kept
_NACC = 4           # independent accumulators for the sum of squares


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(jnp.bfloat16)


def _kernel(x_ref, w_ref, o_ref, w32_ref, *, block_rows, hidden):
    nslab = hidden // _LANES
    inv_hidden = 1.0 / hidden
    cols = [slice(k * _LANES, (k + 1) * _LANES) for k in range(nslab)]

    # The weight as float32, replicated over the 16 rows of a chunk, once per call.
    @pl.when(pl.program_id(0) == 0)
    def _init():
        for c in cols:
            w = w_ref[:, c].astype(jnp.float32)                       # (1, 128)
            w32_ref[:, c] = jnp.broadcast_to(w, (_CHUNK, _LANES))

    for i in range(block_rows // _CHUNK):
        rows = slice(i * _CHUNK, (i + 1) * _CHUNK)

        # Pass A: float32 sum of squares, folded over the lane-aligned column slabs first so that
        # only one lane reduction per chunk is needed.
        accs = [None] * _NACC
        for k, c in enumerate(cols):
            xf = x_ref[rows, c].astype(jnp.float32)                   # (16, 128)
            sq = xf * xf
            j = k % _NACC
            accs[j] = sq if accs[j] is None else accs[j] + sq
        accs = [a for a in accs if a is not None]
        while len(accs) > 1:
            accs = [accs[j] + accs[j + 1] if j + 1 < len(accs) else accs[j]
                    for j in range(0, len(accs), 2)]
        ss = jnp.sum(accs[0], axis=1)[:, None]                        # (16, 1)
        ssb = jnp.broadcast_to(ss, (_CHUNK, _LANES))                  # full tiles from here on
        rb = jax.lax.rsqrt(ssb * inv_hidden + EPS)

        # Pass B: normalize in float32, round to bf16, multiply by the weight, round to bf16.
        # The product of two bf16 values is exact in float32, so this is the bf16 multiply.
        for c in cols:
            xf = x_ref[rows, c].astype(jnp.float32)
            nb = (xf * rb).astype(jnp.bfloat16)
            o_ref[rows, c] = (nb.astype(jnp.float32) * w32_ref[:, c]).astype(jnp.bfloat16)


def _pallas(x, weight, block_rows):
    rows, hidden = x.shape
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, block_rows=block_rows, hidden=hidden),
        out_shape=jax.ShapeDtypeStruct((rows, hidden), jnp.bfloat16),
        grid=(rows // block_rows,),
        in_specs=[
            pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
            pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((block_rows, hidden), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((_CHUNK, hidden), jnp.float32)],
        **kwargs,
    )(x, weight.reshape(1, hidden))


def run(x, weight):
    rows, hidden = x.shape
    if (x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16
            and rows >= _MIN_ROWS and rows % _BLOCK_ROWS == 0 and hidden % _LANES == 0):
        return _pallas(x, weight, _BLOCK_ROWS)
    return _xla(x, weight)
