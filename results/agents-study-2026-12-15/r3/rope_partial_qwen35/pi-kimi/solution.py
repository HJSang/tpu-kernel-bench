import math
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_INV_FREQ = (np.float32(1.0) / np.float32(10000000.0) **
             (np.arange(0, 64, 2, dtype=np.float32) / np.float32(64.0)))


def _kernel(q_ref, k_ref, pos_ref, freq_ref, q_out, k_out):
    q = q_ref[...]
    k = k_ref[...]
    groups = pos_ref.shape[0] // q_ref.shape[0]
    group = pl.program_id(0) % groups
    all_pos = pos_ref[...].astype(jnp.float32).reshape((groups, q_ref.shape[0]))
    selected = (jnp.arange(groups, dtype=jnp.int32) == group)[:, None]
    pos = jnp.sum(jnp.where(selected, all_pos, 0.0), axis=0)
    inv_freq = freq_ref[...]
    angle = pos[:, None] * inv_freq[None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angle).astype(jnp.bfloat16)[:, None, :]

    cos = jnp.concatenate((cos, cos), axis=-1)
    sin = jnp.concatenate((sin, sin), axis=-1)

    def rotate(x):
        x64 = x[..., :64]
        rotated = jnp.concatenate((-x64[..., 32:], x64[..., :32]), axis=-1)
        result = ((x64 * cos).astype(jnp.bfloat16) +
                  (rotated * sin).astype(jnp.bfloat16))
        return jnp.concatenate((result, x[..., 64:]), axis=-1)

    q_out[...] = rotate(q)
    k_out[...] = rotate(k)


def run(q, k, positions):
    tokens = q.shape[0]
    block_tokens = 8 if tokens % 8 == 0 else tokens
    grid = (tokens // block_tokens,)
    q_spec = pl.BlockSpec((block_tokens, 24, 256), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block_tokens, 4, 256), lambda i: (i, 0, 0))
    pos_block = 128 if tokens % 128 == 0 else tokens
    groups = pos_block // block_tokens
    p_spec = pl.BlockSpec((pos_block,), lambda i: (i // groups,))
    inv_freq = jnp.asarray(_INV_FREQ)
    f_spec = pl.BlockSpec((32,), lambda i: (0,))
    out_shape = (jax.ShapeDtypeStruct(q.shape, q.dtype),
                 jax.ShapeDtypeStruct(k.shape, k.dtype))
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _kernel,
        out_shape=out_shape,
        grid=grid,
        in_specs=(q_spec, k_spec, p_spec, f_spec),
        out_specs=(q_spec, k_spec),
        **kwargs,
    )(q, k, positions, inv_freq)
