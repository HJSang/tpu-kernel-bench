"""Interleaved DeepSeek YaRN RoPE for TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_BLOCK = 16


def _correction(rotations):
    return 64.0 * jnp.log(4096.0 / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(10000.0))


def _angles(positions, dim):
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = 10000.0 ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (40.0 * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    return jnp.cos(angle).astype(jnp.bfloat16), jnp.sin(angle).astype(jnp.bfloat16)


def _rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _permute(words, indices):
    reordered = jnp.take_along_axis(
        words, indices, axis=1, mode="promise_in_bounds", wrap_negative_indices=False
    )
    return pltpu.bitcast(reordered, jnp.bfloat16)


def _query_kernel(q_ref, cos_ref, signed_sin_ref, out_ref):
    # One 32-bit word holds the same channel of two neighboring heads.
    # All source indices are in one 128-lane tile.
    lane = jax.lax.broadcasted_iota(jnp.int32, (64, 64), 1)
    direct = ((lane & 31) << 1) | (lane >> 5)
    cross = direct ^ 1
    for t in range(q_ref.shape[0]):
        words = pltpu.bitcast(q_ref[t, :, :], jnp.int32)
        # Produce [a, b] and [b, a] directly in output order.
        x = _permute(words, direct)
        y = _permute(words, cross)
        # Load 2D rows so the only broadcast is along the head dimension.
        c = cos_ref[t : t + 1, :]
        s = signed_sin_ref[t : t + 1, :]
        out_ref[t, :, :] = x * c + y * s


def _rotate_queries(q, cos, sin):
    q_spec = pl.BlockSpec((_BLOCK, 128, 64), lambda i: (i, 0, 0))
    trig_spec = pl.BlockSpec((_BLOCK, 64), lambda i: (i, 0))
    kernel = pl.pallas_call(
        _query_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(q.shape[0] // _BLOCK,),
        in_specs=(q_spec, trig_spec, trig_spec),
        out_specs=q_spec,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    # Arrange coefficients once per token, shared by all 128 heads.
    return kernel(
        q, jnp.concatenate([cos, cos], axis=1), jnp.concatenate([-sin, sin], axis=1)
    )


def run(q_pe, k_pe, positions):
    cos, sin = _angles(positions, q_pe.shape[-1])
    n = q_pe.shape[0]
    if n > 64 and n % _BLOCK == 0:
        q_out = _rotate_queries(q_pe, cos, sin)
    else:
        q_out = _rotate(q_pe, cos[:, None, :], sin[:, None, :])
    return q_out, _rotate(k_pe, cos, sin)
