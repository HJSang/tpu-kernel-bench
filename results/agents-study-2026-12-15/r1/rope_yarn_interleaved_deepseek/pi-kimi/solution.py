"""Fused DeepSeek-V3 interleaved YaRN RoPE for TPU."""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _make_inv_freq():
    j = np.arange(32, dtype=np.float32)
    pos_freqs = np.power(np.float32(10000.0), 2.0 * j / np.float32(64.0)).astype(np.float32)
    ramp = np.clip((j - np.float32(10.0)) / np.float32(13.0), 0.0, 1.0).astype(np.float32)
    extrapolation = (1.0 / pos_freqs).astype(np.float32)
    interpolation = (1.0 / (np.float32(40.0) * pos_freqs)).astype(np.float32)
    return (interpolation * ramp + extrapolation * (1.0 - ramp)).astype(np.float32)


_INV_FREQ = _make_inv_freq()


def _kernel(q_ref, k_ref, pos_ref, inv_ref, q_out_ref, k_out_ref, block_tokens):
    positions = pos_ref[:, 0].astype(jnp.float32)
    angle = positions[:, None] * inv_ref[...][None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16)
    sin = jnp.sin(angle).astype(jnp.bfloat16)

    # Four heads fill a native 128-wide vector.  Stack restores the
    # per-head [rotated-even, rotated-odd] output layout after rotation.
    q = q_ref[...].reshape(block_tokens, 32, 128, 2)
    a, b = q[..., 0], q[..., 1]
    qc = jnp.tile(cos, (1, 4))[:, None, :]
    qs = jnp.tile(sin, (1, 4))[:, None, :]
    first = (a * qc - b * qs).reshape(block_tokens, 32, 4, 32)
    second = (b * qc + a * qs).reshape(block_tokens, 32, 4, 32)
    q_rot = jnp.stack((first, second), axis=-2)
    q_out_ref[...] = q_rot.reshape(block_tokens, 8192)

    k = k_ref[...].reshape(block_tokens, 32, 2)
    a, b = k[..., 0], k[..., 1]
    k_out_ref[...] = jnp.concatenate((a * cos - b * sin, b * cos + a * sin), axis=-1)


def run(q_pe, k_pe, positions):
    tokens = q_pe.shape[0]
    # Small decode blocks expose several iterations to the software pipeline;
    # larger prefill blocks amortize loop and angle-setup overhead.
    block_tokens = 8 if tokens == 64 else 64
    grid = (pl.cdiv(tokens, block_tokens),)
    q_flat = q_pe.reshape(tokens, 8192)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    inv_freq = jnp.asarray(_INV_FREQ)
    q_out, k_out = pl.pallas_call(
        lambda q, k, p, inv, qo, ko: _kernel(q, k, p, inv, qo, ko, block_tokens),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=grid,
            in_specs=(
                pl.BlockSpec((block_tokens, 8192), lambda i: (i, 0)),
                pl.BlockSpec((block_tokens, 64), lambda i: (i, 0)),
                pl.BlockSpec((block_tokens, 1), lambda i: (i, 0)),
                pl.BlockSpec((32,), lambda i: (0,)),
            ),
            out_specs=(
                pl.BlockSpec((block_tokens, 8192), lambda i: (i, 0)),
                pl.BlockSpec((block_tokens, 64), lambda i: (i, 0)),
            ),
        ),
        out_shape=(jax.ShapeDtypeStruct(q_flat.shape, q_flat.dtype),
                   jax.ShapeDtypeStruct(k_pe.shape, k_pe.dtype)),
        **kwargs,
    )(q_flat, k_pe, positions[:, None], inv_freq)
    return q_out.reshape(q_pe.shape), k_out
