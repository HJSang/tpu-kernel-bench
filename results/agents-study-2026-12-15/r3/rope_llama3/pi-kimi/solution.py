import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _make_inv():
    exponent = np.arange(0, 128, 2, dtype=np.float32) / np.float32(128.0)
    inv0 = np.float32(1.0) / (np.float32(500000.0) ** exponent)
    wavelength = np.float32(2.0 * np.pi) / inv0
    low = np.where(wavelength > 8192.0, inv0 / np.float32(8.0), inv0)
    smooth = (np.float32(8192.0) / wavelength - np.float32(1.0)) / np.float32(3.0)
    smoothed = (np.float32(1.0) - smooth) * low / np.float32(8.0) + smooth * low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, low).astype(np.float32)


_INV = _make_inv()


def _rope_kernel(q_ref, k_ref, pos_ref, inv_ref, q_out_ref, k_out_ref):
    pos = pos_ref[...].astype(jnp.float32)
    freq = pos[:, None] * inv_ref[...][None, :]
    cos = jnp.cos(freq).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(freq).astype(jnp.bfloat16)[:, None, :]

    q = q_ref[...]
    q_lo = q[..., :64] * cos - q[..., 64:] * sin
    q_hi = q[..., 64:] * cos + q[..., :64] * sin
    q_out_ref[...] = jnp.concatenate((q_lo, q_hi), axis=-1).astype(jnp.bfloat16)

    k = k_ref[...]
    k_lo = k[..., :64] * cos - k[..., 64:] * sin
    k_hi = k[..., 64:] * cos + k[..., :64] * sin
    k_out_ref[...] = jnp.concatenate((k_lo, k_hi), axis=-1).astype(jnp.bfloat16)


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 128 if tokens >= 128 else tokens
    grid = (pl.cdiv(tokens, block_tokens),)
    specs = [
        pl.BlockSpec((block_tokens, 32, 128), lambda i: (i, 0, 0)),
        pl.BlockSpec((block_tokens, 8, 128), lambda i: (i, 0, 0)),
        pl.BlockSpec((block_tokens,), lambda i: (i,)),
        pl.BlockSpec((64,), lambda i: (0,)),
    ]
    out_specs = [
        pl.BlockSpec((block_tokens, 32, 128), lambda i: (i, 0, 0)),
        pl.BlockSpec((block_tokens, 8, 128), lambda i: (i, 0, 0)),
    ]
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _rope_kernel,
        grid=grid,
        in_specs=specs,
        out_specs=out_specs,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)),
        **kwargs,
    )(q, k, positions, jnp.asarray(_INV))
