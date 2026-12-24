"""Gemma 3 sandwich normalization on a single TPU TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _rmsnorm(x, weight):
    xf = x.astype(jnp.float32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    return (normed * (1.0 + weight.astype(jnp.float32))).astype(jnp.bfloat16)


def _inv_rms(xf):
    ss = jnp.sum(xf * xf, axis=-1, keepdims=True)
    scale = jax.lax.rsqrt(ss * (1.0 / xf.shape[1]) + 1e-6)
    # A lane reduction already replicates the result over the 128 lanes.
    return jnp.broadcast_to(scale, (xf.shape[0], 128))


def _gain(weight):
    w = weight.astype(jnp.float32)[None, :]
    return jnp.broadcast_to(1.0 + w, (8, weight.shape[0]))


def _scale(xf, inv, gain):
    # Replicate whole 8x128 vectors, without shuffles within a vector.
    inv = jax.lax.concatenate([inv] * (xf.shape[1] // 128), dimension=1)
    gain = jax.lax.concatenate([gain, gain], dimension=0)
    return (xf * inv * gain).astype(jnp.bfloat16)


def _norm_pass(x, weight, out, inv, gain, expanded, residual=None):
    # Keep expanded values in VMEM across the reduction. Each 16-row slice
    # alone would take 84 float32 vector registers at full width.
    @pl.loop(0, x.shape[0], step=16)
    def reduce_rows(i):
        rows = pl.ds(i, 16)
        values = x[rows, :].astype(jnp.float32)
        expanded[rows, :] = values
        inv[rows, :] = _inv_rms(values)

    gain[...] = _gain(weight[...])

    @pl.loop(0, x.shape[0], step=16)
    def scale_rows(i):
        rows = pl.ds(i, 16)
        y = _scale(expanded[rows, :], inv[rows, :], gain[...])
        if residual is not None:
            y = residual[rows, :] + y
        out[rows, :] = y


def _sandwich_kernel(x, residual, post_w, ffn_w, h, ffn, inv, gain, expanded):
    _norm_pass(x, post_w, h, inv, gain, expanded, residual)
    # Reuse the on-chip bf16 output and the same float32 scratch space.
    _norm_pass(h, ffn_w, ffn, inv, gain, expanded)


def _prefill(x, residual, post_w, ffn_w, block_rows=128):
    tokens, width = x.shape
    tile = pl.BlockSpec((block_rows, width), lambda i: (i, 0))
    weight = pl.BlockSpec((width,), lambda i: (0,))
    out = jax.ShapeDtypeStruct(x.shape, x.dtype)
    options = {}
    if jax.default_backend() != "tpu":
        options["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _sandwich_kernel,
        grid=(tokens // block_rows,),
        in_specs=(tile, tile, weight, weight),
        out_specs=(tile, tile),
        out_shape=(out, out),
        scratch_shapes=(
            pltpu.VMEM((block_rows, 128), jnp.float32),
            pltpu.VMEM((8, width), jnp.float32),
            pltpu.VMEM((block_rows, width), jnp.float32),
        ),
        # Allow independent partial sums in the two float32 reductions.
        compiler_params=pltpu.CompilerParams(shape_invariant_numerics=False),
        **options,
    )(x, residual, post_w, ffn_w)


def run(attn_out, residual, post_attention_weight, pre_feedforward_weight):
    if attn_out.shape == (8192, 5376):
        return _prefill(attn_out, residual, post_attention_weight, pre_feedforward_weight)
    h = residual + _rmsnorm(attn_out, post_attention_weight)
    return h, _rmsnorm(h, pre_feedforward_weight)
