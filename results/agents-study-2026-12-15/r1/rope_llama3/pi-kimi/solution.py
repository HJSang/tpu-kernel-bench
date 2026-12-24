import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _make_inv_freq():
    exponent = np.arange(0, 128, 2, dtype=np.float32) / 128
    inv0 = np.float32(1.0) / (np.float32(500000.0) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


_INV_FREQ = _make_inv_freq()


def _sin_cos(x):
    # Cody-Waite reduction. 6.28125 has enough trailing zero bits that
    # n * 6.28125 is exact throughout the contract's position range.
    n = jnp.round(x * np.float32(0.15915494309189535))
    r = x - n * np.float32(6.28125)
    r = r - n * np.float32(0.0019353071795864769)
    quadrant = jnp.round(r * np.float32(0.6366197723675814)).astype(jnp.int32)
    y = r - quadrant.astype(jnp.float32) * np.float32(1.5707963267948966)
    y2 = y * y
    s = y * (np.float32(1.0) + y2 * (np.float32(-0.16666666666666666) +
             y2 * np.float32(0.008333333333333333)))
    c = np.float32(1.0) + y2 * (np.float32(-0.5) + y2 *
        (np.float32(0.041666666666666664) + y2 * np.float32(-0.001388888888888889)))
    q = quadrant & 3
    odd = (q & 1) != 0
    negative_s = (q & 2) != 0
    negative_c = (q == 1) | (q == 2)
    s, c = jnp.where(odd, c, s), jnp.where(odd, s, c)
    s = jnp.where(negative_s, -s, s)
    c = jnp.where(negative_c, -c, c)
    return s, c


def _rope_kernel(q_ref, k_ref, pos_ref, inv_ref, q_out_ref, k_out_ref):
    pos = pos_ref[:, 0].astype(jnp.float32)
    freqs = pos[:, None] * inv_ref[:][None, :]
    sin64, cos64 = _sin_cos(freqs.reshape((-1, 128)))
    sin64 = sin64.reshape(freqs.shape).astype(jnp.bfloat16)
    cos64 = cos64.reshape(freqs.shape).astype(jnp.bfloat16)
    cos = jnp.concatenate((cos64, cos64), axis=1)[:, None, :]
    sin = jnp.concatenate((sin64, sin64), axis=1)[:, None, :]

    q = q_ref[:]
    q_rot = jnp.concatenate((-q[:, :, 64:], q[:, :, :64]), axis=2)
    q_out_ref[:] = (q * cos + q_rot * sin).astype(jnp.bfloat16)

    k = k_ref[:]
    k_rot = jnp.concatenate((-k[:, :, 64:], k[:, :, :64]), axis=2)
    k_out_ref[:] = (k * cos + k_rot * sin).astype(jnp.bfloat16)


def _rope(q, k, positions, block_tokens):
    tokens = q.shape[0]
    grid = ((tokens + block_tokens - 1) // block_tokens,)
    q_spec = pl.BlockSpec((block_tokens, 32, 128), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block_tokens, 8, 128), lambda i: (i, 0, 0))
    p_spec = pl.BlockSpec((block_tokens, 1), lambda i: (i, 0))
    inv_spec = pl.BlockSpec((64,), lambda i: (0,))
    kwargs = dict(
        grid=grid,
        in_specs=[q_spec, k_spec, p_spec, inv_spec],
        out_specs=[q_spec, k_spec],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)],
    )
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(_rope_kernel, **kwargs)(
        q, k, positions.reshape((tokens, 1)), jnp.asarray(_INV_FREQ))


def run(q, k, positions):
    block_tokens = 128 if q.shape[0] == 8192 else 64
    return _rope(q, k, positions, block_tokens)
