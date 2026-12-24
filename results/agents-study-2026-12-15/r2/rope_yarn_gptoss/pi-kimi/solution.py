"""Fused gpt-oss YaRN rotary embedding for TPU."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))
_lo = max(64 * math.log(4096 / (32 * 2 * math.pi)) / (2 * math.log(150000.0)), 0)
_hi = min(64 * math.log(4096 / (2 * math.pi)) / (2 * math.log(150000.0)), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
_INV_FREQ = jnp.asarray(((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32))
_FACTOR = np.float32(1 + 0.1 * math.log(32))


def _kernel(q_ref, k_ref, pos_ref, freq_ref, q_out_ref, k_out_ref):
    pos = pos_ref[...].astype(jnp.float32)
    phase = pos[:, None] * freq_ref[...][None, :]
    cos = (jnp.cos(phase) * _FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * _FACTOR).astype(jnp.bfloat16)[:, None, :]

    cos = jnp.concatenate((cos, cos), axis=-1)
    sin = jnp.concatenate((-sin, sin), axis=-1)

    q = q_ref[...]
    q_swapped = jnp.concatenate((q[..., 32:], q[..., :32]), axis=-1)
    q_out_ref[...] = (q * cos + q_swapped * sin).astype(jnp.bfloat16)

    k = k_ref[...]
    k_swapped = jnp.concatenate((k[..., 32:], k[..., :32]), axis=-1)
    k_out_ref[...] = (k * cos + k_swapped * sin).astype(jnp.bfloat16)


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 128 if tokens > 128 else tokens
    grid = ((tokens + block_tokens - 1) // block_tokens,)

    def q_index(i):
        return (i, 0, 0)

    def pos_index(i):
        return (i,)

    interpret = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _kernel,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)),
        grid=grid,
        in_specs=(
            pl.BlockSpec((block_tokens, 64, 64), q_index),
            pl.BlockSpec((block_tokens, 8, 64), q_index),
            pl.BlockSpec((block_tokens,), pos_index),
            pl.BlockSpec((32,), lambda i: (0,)),
        ),
        out_specs=(
            pl.BlockSpec((block_tokens, 64, 64), q_index),
            pl.BlockSpec((block_tokens, 8, 64), q_index),
        ),
        **interpret,
    )(q, k, positions, _INV_FREQ)
