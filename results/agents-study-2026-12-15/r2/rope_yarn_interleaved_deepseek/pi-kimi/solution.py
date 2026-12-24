import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _inverse_freq():
    j = np.arange(32, dtype=np.float32)
    pos_freqs = np.power(np.float32(10000.0), 2.0 * j / np.float32(64.0)).astype(np.float32)
    low = math.floor(64.0 * math.log(4096.0 / (32.0 * 2.0 * math.pi)) / (2.0 * math.log(10000.0)))
    high = math.ceil(64.0 * math.log(4096.0 / (2.0 * math.pi)) / (2.0 * math.log(10000.0)))
    ramp = np.clip((j - np.float32(low)) / np.float32(high - low), 0.0, 1.0).astype(np.float32)
    return ((1.0 / (np.float32(40.0) * pos_freqs)) * ramp +
            (1.0 / pos_freqs) * (1.0 - ramp)).astype(np.float32)


_INV = _inverse_freq()


def _make_kernel(n):
    def kernel(q_ref, k_ref, pos_ref, inv_ref, q_out, k_out):
        pos = pos_ref[:].astype(jnp.float32)
        angle = pos[:, None] * inv_ref[:][None, :]
        cos = jnp.cos(angle).astype(jnp.bfloat16)[:, None, :]
        sin = jnp.sin(angle).astype(jnp.bfloat16)[:, None, :]

        x = q_ref[:].reshape(n, 128, 32, 2)
        a = x[:, :, :, 0]
        b = x[:, :, :, 1]
        first = a * cos - b * sin
        second = b * cos + a * sin
        q_out[:] = jnp.concatenate((first, second), axis=-1).reshape(n, 8192)

        x = k_ref[:].reshape(n, 32, 2)
        a = x[:, :, 0]
        b = x[:, :, 1]
        first = a * cos[:, 0, :] - b * sin[:, 0, :]
        second = b * cos[:, 0, :] + a * sin[:, 0, :]
        k_out[:] = jnp.concatenate((first, second), axis=-1).reshape(n // 2, 128)
    return kernel


def _rotate_jax(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return jnp.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def run(q_pe, k_pe, positions):
    tokens = q_pe.shape[0]
    if tokens % 16:
        angle = positions.astype(jnp.float32)[:, None] * jnp.asarray(_INV)[None, :]
        cos = jnp.cos(angle).astype(jnp.bfloat16)
        sin = jnp.sin(angle).astype(jnp.bfloat16)
        return (_rotate_jax(q_pe, cos[:, None, :], sin[:, None, :]),
                _rotate_jax(k_pe, cos, sin))

    n = 128 if tokens % 128 == 0 else tokens
    q2 = q_pe.reshape(tokens, 8192)
    k2 = k_pe.reshape(tokens // 2, 128)
    qb = pl.BlockSpec((n, 8192), lambda i: (i, 0))
    kb = pl.BlockSpec((n // 2, 128), lambda i: (i, 0))
    pb = pl.BlockSpec((n,), lambda i: (i,))
    ib = pl.BlockSpec((32,), lambda i: (0,))
    outs = pl.pallas_call(
        _make_kernel(n),
        out_shape=(jax.ShapeDtypeStruct(q2.shape, q2.dtype),
                   jax.ShapeDtypeStruct(k2.shape, k2.dtype)),
        grid=(tokens // n,),
        in_specs=(qb, kb, pb, ib),
        out_specs=(qb, kb),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=64 * 1024 * 1024),
        name="rope_yarn_interleaved",
    )(q2, k2, positions, jnp.asarray(_INV))
    return outs[0].reshape(q_pe.shape), outs[1].reshape(k_pe.shape)
