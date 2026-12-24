"""Llama RMSNorm with a single HBM pass for 4096-wide prefill."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EPS = 1e-5
_ROWS = 512
_WIDTH = 4096
_LANES = 128
_STATS_ROWS = 32
_SCALE_ROWS = 16


def _prefill_kernel(x_ref, weight_ref, out_ref, scratch):
    # Form independent sums of squares across 16 groups of 256 columns.
    # Each lane then holds the sum for columns congruent modulo 128.
    @pl.loop(0, _ROWS, step=_STATS_ROWS)
    def partial_sums(i):
        rows = pl.ds(i, _STATS_ROWS)
        x = x_ref[rows, :].astype(jnp.float32)
        groups = jnp.split(x, _WIDTH // (2 * _LANES), axis=1)
        partial = sum(group * group for group in groups)
        scratch[rows, :] = partial[:, :_LANES] + partial[:, _LANES:]

    # Batch the cross-lane reductions to overlap their latency. Reuse the
    # scratch buffer for row scales replicated over one vector tile.
    sums = jnp.sum(scratch[...], axis=1, keepdims=True)
    inv_rms = jax.lax.rsqrt(sums * (1.0 / _WIDTH) + _EPS)
    scratch[...] = jnp.broadcast_to(inv_rms, (_ROWS, _LANES))

    weight = weight_ref[...]

    @pl.loop(0, _ROWS, step=_SCALE_ROWS)
    def scale(i):
        rows = pl.ds(i, _SCALE_ROWS)
        x = x_ref[rows, :].astype(jnp.float32)
        factors = jnp.concatenate([scratch[rows, :]] * (_WIDTH // _LANES), axis=1)
        normalized = (x * factors).astype(jnp.bfloat16)
        out_ref[rows, :] = normalized * weight


def run(x, weight):
    if x.shape != (8192, _WIDTH):
        xf = x.astype(jnp.float32)
        normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + _EPS)
        return weight * normed.astype(jnp.bfloat16)

    block = pl.BlockSpec((_ROWS, _WIDTH), lambda i: (i, 0))
    weights = pl.BlockSpec((_SCALE_ROWS, _WIDTH), lambda i: (0, 0))
    options = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _prefill_kernel,
        grid=(x.shape[0] // _ROWS,),
        in_specs=[block, weights],
        out_specs=block,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        scratch_shapes=[pltpu.VMEM((_ROWS, _LANES), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **options,
    )(x, jnp.broadcast_to(weight, (_SCALE_ROWS, _WIDTH)))
