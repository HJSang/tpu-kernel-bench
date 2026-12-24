"""Qwen3.5 RMSNorm (1 + weight): single-HBM-pass Pallas kernel for the large prefill shape.

XLA's plain-JAX program reads x from HBM twice (row reduction, then the scaling map). The kernel below
streams 256-row blocks through VMEM once: per 16-row tile group it sums squares from VMEM, takes one
lane reduction + rsqrt, and re-reads the same VMEM tiles for the scaled output. Small / odd shapes keep
the baseline's XLA path unchanged.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6

_LANES = 128      # lane width of a vector tile
_ROWS = 16        # rows of one bf16 vector tile (two f32 tiles)
_BLOCK_ROWS = 256  # rows per grid step: 2.6 MB of bf16, ~10.5 MB double-buffered in + out
_CHAINS = 4       # independent sum-of-squares accumulators (short add dependency chains)
_MIN_ROWS = 2048  # below this the XLA program is overhead-bound: keep the baseline path


def _xla(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _make_kernel(block_rows, width):
    ncol = width // _LANES
    nrow = block_rows // _ROWS
    inv_width = 1.0 / width

    def kernel(x_ref, w_ref, o_ref, g_ref):
        # w_ref holds f32 (1 + weight); broadcast to one 16-row tile group once, kept in VMEM.
        @pl.when(pl.program_id(0) == 0)
        def _():
            g_ref[...] = jnp.broadcast_to(w_ref[...], (_ROWS, width))

        for r in range(nrow):
            rows = pl.ds(r * _ROWS, _ROWS)
            # Pass A: sum of squares over the row's column tiles (elementwise adds, one lane reduce).
            accs = [None] * _CHAINS
            for c in range(ncol):
                v = x_ref[rows, pl.ds(c * _LANES, _LANES)].astype(jnp.float32)
                sq = v * v
                k = c % _CHAINS
                accs[k] = sq if accs[k] is None else accs[k] + sq
            accs = [a for a in accs if a is not None]
            while len(accs) > 1:
                accs = [accs[i] + accs[i + 1] if i + 1 < len(accs) else accs[i]
                        for i in range(0, len(accs), 2)]
            ss = jnp.sum(accs[0], axis=1)[:, None]                  # (16, 1)
            scale = jax.lax.rsqrt(ss * inv_width + EPS)
            scale = jnp.broadcast_to(scale, (_ROWS, _LANES))
            # Pass B: re-read the tiles from VMEM, scale, apply (1 + w), cast once, store.
            for c in range(ncol):
                cols = pl.ds(c * _LANES, _LANES)
                v = x_ref[rows, cols].astype(jnp.float32)
                o_ref[rows, cols] = ((v * scale) * g_ref[:, cols]).astype(jnp.bfloat16)

    return kernel


def _pallas(x, weight):
    rows, width = x.shape
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    gain = (1.0 + weight.astype(jnp.float32)).reshape(1, width)
    return pl.pallas_call(
        _make_kernel(_BLOCK_ROWS, width),
        out_shape=jax.ShapeDtypeStruct((rows, width), jnp.bfloat16),
        grid=(rows // _BLOCK_ROWS,),
        in_specs=[
            pl.BlockSpec((_BLOCK_ROWS, width), lambda i: (i, 0)),
            pl.BlockSpec((1, width), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((_BLOCK_ROWS, width), lambda i: (i, 0)),
        scratch_shapes=[pltpu.VMEM((_ROWS, width), jnp.float32)],
        interpret=interpret,
    )(x, gain)


def run(x, weight):
    rows, width = x.shape
    if (rows >= _MIN_ROWS and rows % _BLOCK_ROWS == 0 and width % _LANES == 0
            and x.dtype == jnp.bfloat16 and weight.dtype == jnp.bfloat16):
        return _pallas(x, weight)
    return _xla(x, weight)
