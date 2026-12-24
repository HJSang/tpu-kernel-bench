import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


_EXPONENT = np.arange(0, 64, 2, dtype=np.float32) / np.float32(64.0)
_INV_FREQ = (np.float32(1.0) / np.float32(10000000.0) ** _EXPONENT).astype(np.float32)


def _kernel(q_ref, k_ref, pos_ref, freq_ref, q_out_ref, k_out_ref):
    q = q_ref[...]
    k = k_ref[...]
    positions = pos_ref[:, 0]
    inv_freq = freq_ref[...]
    angles = positions.astype(jnp.float32)[:, None] * inv_freq[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rope(x):
        x1 = x[..., :32]
        x2 = x[..., 32:64]
        first = (x1 * cos).astype(jnp.bfloat16) - (x2 * sin).astype(jnp.bfloat16)
        second = (x2 * cos).astype(jnp.bfloat16) + (x1 * sin).astype(jnp.bfloat16)
        return jnp.concatenate((first, second, x[..., 64:]), axis=-1)

    q_out_ref[...] = rope(q)
    k_out_ref[...] = rope(k)


def _rope(x, positions):
    angles = positions.astype(jnp.float32)[:, None, None] * jnp.asarray(_INV_FREQ)[None, None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    x1 = x[..., :32]
    x2 = x[..., 32:64]
    first = (x1 * cos).astype(jnp.bfloat16) - (x2 * sin).astype(jnp.bfloat16)
    second = (x2 * cos).astype(jnp.bfloat16) + (x1 * sin).astype(jnp.bfloat16)
    return jnp.concatenate((first.astype(jnp.bfloat16), second.astype(jnp.bfloat16), x[..., 64:]), axis=-1)


def run(q, k, positions):
    tokens = q.shape[0]
    if tokens <= 64:
        return _rope(q, positions), _rope(k, positions)
    block_tokens = 256
    grid = (tokens // block_tokens,)
    block_shape = (block_tokens, q.shape[1], q.shape[2])
    k_block_shape = (block_tokens, k.shape[1], k.shape[2])

    def q_index(i):
        return (i, 0, 0)

    def k_index(i):
        return (i, 0, 0)

    def pos_index(i):
        return (i, 0)

    def freq_index(i):
        return (0,)

    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    return pl.pallas_call(
        _kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec(block_shape, q_index),
            pl.BlockSpec(k_block_shape, k_index),
            pl.BlockSpec((block_tokens, 1), pos_index),
            pl.BlockSpec((32,), freq_index),
        ],
        out_specs=[
            pl.BlockSpec(block_shape, q_index),
            pl.BlockSpec(k_block_shape, k_index),
        ],
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype), jax.ShapeDtypeStruct(k.shape, k.dtype)),
        interpret=interpret,
    )(q, k, positions[:, None], jnp.asarray(_INV_FREQ))
