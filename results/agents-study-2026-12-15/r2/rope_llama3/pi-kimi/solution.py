import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _make_inverse_frequencies():
    exponent = np.arange(0, 128, 2, dtype=np.float32) / np.float32(128)
    inv0 = np.float32(1.0) / (np.asarray(500000.0, np.float32) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    inv = np.where(medium, smoothed, scaled_low).astype(np.float32)
    return np.pad(inv, (0, 64))


_INV = _make_inverse_frequencies()


def _kernel(q_ref, k_ref, pos_ref, inv_ref, q_out_ref, k_out_ref):
    pos = pos_ref[:].astype(jnp.float32)
    angles = pos[:, None] * inv_ref[:64][None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    q = q_ref[:]
    q_lo = q[..., :64]
    q_hi = q[..., 64:]
    q_rot_lo = q_lo * cos - q_hi * sin
    q_rot_hi = q_hi * cos + q_lo * sin
    q_out_ref[:] = jnp.concatenate((q_rot_lo, q_rot_hi), axis=-1)

    k = k_ref[:]
    k_lo = k[..., :64]
    k_hi = k[..., 64:]
    k_rot_lo = k_lo * cos - k_hi * sin
    k_rot_hi = k_hi * cos + k_lo * sin
    k_out_ref[:] = jnp.concatenate((k_rot_lo, k_rot_hi), axis=-1)


def _apply(q, k, positions, block_tokens):
    grid = ((q.shape[0] + block_tokens - 1) // block_tokens,)
    q_spec = pl.BlockSpec((block_tokens, 32, 128), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block_tokens, 8, 128), lambda i: (i, 0, 0))
    pos_spec = pl.BlockSpec((block_tokens,), lambda i: (i,))
    inv_spec = pl.BlockSpec((128,), lambda i: (0,))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out_shape = (
        jax.ShapeDtypeStruct(q.shape, q.dtype),
        jax.ShapeDtypeStruct(k.shape, k.dtype),
    )
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=(q_spec, k_spec, pos_spec, inv_spec),
        out_specs=(q_spec, k_spec),
        out_shape=out_shape,
        **kwargs,
    )(q, k, positions, jnp.asarray(_INV))


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 128 if tokens >= 128 else tokens
    return _apply(q, k, positions, block_tokens)
