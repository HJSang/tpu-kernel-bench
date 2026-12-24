import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


j = np.arange(32, dtype=np.float32)
p = np.float32(150000.0) ** (2 * j / np.float32(64))
lo = max(64 * math.log(4096 / (32 * 2 * math.pi)) / (2 * math.log(150000.0)), 0)
hi = min(64 * math.log(4096 / (2 * math.pi)) / (2 * math.log(150000.0)), 63)
ramp = np.clip((j - np.float32(lo)) / np.float32(hi - lo), 0, 1).astype(np.float32)
INV_FREQ = jnp.asarray(((1 - ramp) / p + ramp / (32 * p)).astype(np.float32))
ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))


def _kernel(q_ref, k_ref, pos_ref, freq_ref, q_out_ref, k_out_ref):
    pos = pos_ref[...].astype(jnp.float32)
    phase = pos[:, None] * freq_ref[...][None, :]
    cos = (jnp.cos(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)
    sin = (jnp.sin(phase) * ATTENTION_FACTOR).astype(jnp.bfloat16)

    q = q_ref[...].reshape((q_ref.shape[0], 64, 64))
    q1, q2 = q[..., :32], q[..., 32:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    qr = jnp.concatenate((q1 * c - q2 * s, q2 * c + q1 * s), axis=-1)
    q_out_ref[...] = qr.reshape(q_out_ref.shape).astype(jnp.bfloat16)

    k = k_ref[...].reshape((k_ref.shape[0], 8, 64))
    k1, k2 = k[..., :32], k[..., 32:]
    kr = jnp.concatenate((k1 * c - k2 * s, k2 * c + k1 * s), axis=-1)
    k_out_ref[...] = kr.reshape(k_out_ref.shape).astype(jnp.bfloat16)


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 128 if tokens % 128 == 0 else tokens
    qr = q.reshape((tokens, 32, 128))
    kr = k.reshape((tokens, 4, 128))

    def q_index(i):
        return (i, 0, 0)

    def k_index(i):
        return (i, 0, 0)

    def pos_index(i):
        return (i,)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        _kernel,
        grid=(tokens // block_tokens,),
        in_specs=[
            pl.BlockSpec((block_tokens, 32, 128), q_index),
            pl.BlockSpec((block_tokens, 4, 128), k_index),
            pl.BlockSpec((block_tokens,), pos_index),
            pl.BlockSpec((32,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((block_tokens, 32, 128), q_index),
            pl.BlockSpec((block_tokens, 4, 128), k_index),
        ],
        out_shape=(
            jax.ShapeDtypeStruct(qr.shape, qr.dtype),
            jax.ShapeDtypeStruct(kr.shape, kr.dtype),
        ),
        **kwargs,
    )(qr, kr, positions, INV_FREQ)
    return qo.reshape(q.shape), ko.reshape(k.shape)
