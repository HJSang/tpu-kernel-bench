"""DeepSeek interleaved YaRN RoPE on TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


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
    shuffled = jnp.take_along_axis(
        words, indices, axis=1, mode="promise_in_bounds", wrap_negative_indices=False
    )
    return pltpu.bitcast(shuffled, jnp.bfloat16)


def _query_kernel(q_ref, cos_ref, sin_ref, out_ref):
    # Each word contains the same channel of two adjacent heads. Both
    # heads need the same permutation, so shuffle the packed words once.
    lane = jax.lax.broadcasted_iota(jnp.int32, (64, 64), 1)
    direct = ((lane & 31) << 1) | (lane >> 5)
    crossed = direct ^ 1
    for t in range(q_ref.shape[0]):
        words = pltpu.bitcast(q_ref[t, :, :], jnp.int32)
        ab = _permute(words, direct)
        ba = _permute(words, crossed)
        out_ref[t, :, :] = ab * cos_ref[t:t+1, :] + ba * sin_ref[t:t+1, :]


def _prefill_queries(q, cos, sin):
    # Prepare one row per token for each coefficient in output order.
    c = jnp.concatenate([cos, cos], axis=-1)
    s = jnp.concatenate([-sin, sin], axis=-1)
    block = 16
    q_spec = pl.BlockSpec((block, 128, 64), lambda i: (i, 0, 0))
    angle_spec = pl.BlockSpec((block, 64), lambda i: (i, 0))
    return pl.pallas_call(
        _query_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(q.shape[0] // block,),
        in_specs=(q_spec, angle_spec, angle_spec),
        out_specs=q_spec,
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(q, c, s)


def run(q_pe, k_pe, positions):
    cos, sin = _angles(positions, q_pe.shape[-1])
    tokens = q_pe.shape[0]
    if tokens > 64 and tokens % 16 == 0:
        q_out = _prefill_queries(q_pe, cos, sin)
    else:
        q_out = _rotate(q_pe, cos[:, None, :], sin[:, None, :])
    return q_out, _rotate(k_pe, cos, sin)
