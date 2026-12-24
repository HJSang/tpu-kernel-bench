"""DeepSeek-V3 YaRN rotary embeddings with interleaved inputs."""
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


def _query_kernel(q_ref, coeff_ref, out_ref):
    # Each word contains the same feature of two adjacent heads. Permute
    # whole words, expanding the 64 input columns to [a, b, b, a].
    lane = jax.lax.broadcasted_iota(jnp.int32, (64, 128), 1)
    pair = ((lane >> 5) ^ (lane >> 6)) & 1
    indices = ((lane & 31) << 1) + pair
    for t in range(q_ref.shape[0]):
        words = pltpu.bitcast(q_ref[t], jnp.int32)
        expanded = jnp.take_along_axis(
            words, indices, axis=1, mode="promise_in_bounds",
            wrap_negative_indices=False,
        )
        # [a*cos, b*cos, -b*sin, a*sin] occupies all 128 lanes.
        products = pltpu.bitcast(expanded, jnp.bfloat16) * coeff_ref[t:t + 1, :]
        out_ref[t] = products[:, :64] + products[:, 64:]


def _rotate_queries(q, cos, sin):
    block = 16
    coeff = jnp.concatenate((cos, cos, -sin, sin), axis=1)
    q_spec = pl.BlockSpec((block, 128, 64), lambda i: (i, 0, 0))
    coeff_spec = pl.BlockSpec((block, 128), lambda i: (i, 0))
    return pl.pallas_call(
        _query_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(pl.cdiv(q.shape[0], block),),
        in_specs=(q_spec, coeff_spec),
        out_specs=q_spec,
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )(q, coeff)


def run(q_pe, k_pe, positions):
    cos, sin = _angles(positions, q_pe.shape[-1])
    # Retain the plain XLA path at the decode batch size.
    if q_pe.shape[0] == 64:
        q_out = _rotate(q_pe, cos[:, None, :], sin[:, None, :])
    else:
        q_out = _rotate_queries(q_pe, cos, sin)
    return q_out, _rotate(k_pe, cos, sin)
