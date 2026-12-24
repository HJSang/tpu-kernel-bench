"""Fused Pallas implementation of gpt-oss YaRN rotary embeddings."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_j = np.arange(32, dtype=np.float32)
_p = np.float32(150000.0) ** (2 * _j / np.float32(64))
_correction = lambda n: 64 * math.log(4096 / (n * 2 * math.pi)) / (2 * math.log(150000.0))
_lo, _hi = max(_correction(32), 0), min(_correction(1), 63)
_ramp = np.clip((_j - np.float32(_lo)) / np.float32(_hi - _lo), 0, 1).astype(np.float32)
_INV_FREQ = ((1 - _ramp) / _p + _ramp / (32 * _p)).astype(np.float32)
_INV_FREQ_DEVICE = jnp.asarray(_INV_FREQ)
_ATTENTION_FACTOR = np.float32(1 + 0.1 * math.log(32))


def _rope_kernel(q_ref, k_ref, pos_ref, freq_ref, q_out_ref, k_out_ref):
    pos = pos_ref[:, 0]
    phase = pos.astype(jnp.float32)[:, None] * freq_ref[...][None, :]
    cos = (jnp.cos(phase) * _ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]
    sin = (jnp.sin(phase) * _ATTENTION_FACTOR).astype(jnp.bfloat16)[:, None, :]

    q = q_ref[...]
    q1, q2 = q[..., :32], q[..., 32:]
    q_out_ref[...] = jnp.concatenate((q1 * cos - q2 * sin,
                                      q2 * cos + q1 * sin), axis=-1)

    k = k_ref[...]
    k1, k2 = k[..., :32], k[..., 32:]
    k_out_ref[...] = jnp.concatenate((k1 * cos - k2 * sin,
                                      k2 * cos + k1 * sin), axis=-1)


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 8 if tokens % 8 == 0 else tokens
    shape = (block_tokens, 64, 64)
    k_shape = (block_tokens, 8, 64)
    grid = (tokens // block_tokens,)
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None

    def kernel(q, k, positions, freq):
        return pl.pallas_call(
            _rope_kernel,
            grid=grid,
            in_specs=[
                pl.BlockSpec(shape, lambda i: (i, 0, 0)),
                pl.BlockSpec(k_shape, lambda i: (i, 0, 0)),
                pl.BlockSpec((block_tokens, 1), lambda i: (i, 0)),
                pl.BlockSpec((32,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec(shape, lambda i: (i, 0, 0)),
                pl.BlockSpec(k_shape, lambda i: (i, 0, 0)),
            ],
            out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                       jax.ShapeDtypeStruct(k.shape, k.dtype)],
            interpret=interpret,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=(pltpu.PARALLEL,),
                disable_bounds_checks=True),
        )(q, k, positions[:, None], freq)

    return kernel(q, k, positions, _INV_FREQ_DEVICE)
