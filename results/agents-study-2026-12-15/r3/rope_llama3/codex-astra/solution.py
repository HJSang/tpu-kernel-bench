"""Full-width Llama 3.1 rotary embeddings on TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _signed_frequencies():
    # Compute just the position-independent coefficients at trace time.
    exponent = np.arange(64, dtype=np.float32) / 64
    base = np.float32(1) / np.power(np.float32(500000), exponent)
    wavelength = np.float32(2 * np.pi) / base
    smooth = np.clip((8192 / wavelength - 1) / 3, 0, 1)
    inv = (1 - smooth) * (base / 8) + smooth * base
    # cos is even and sin is odd. This supplies the minus sign on the
    # high-to-low half of the rotation without touching individual heads.
    return jnp.asarray(np.concatenate((-inv, inv)))


def _rope_block(q_ref, k_ref, angles_ref, qo_ref, ko_ref):
    def process_tile(i, _):
        rows = pl.ds(i * 8, 8)
        angles = angles_ref[rows, :]
        c = jnp.cos(angles)
        s = jnp.sin(angles)

        def rotate(x):
            # Broadcast from one 8x128 float32 tile before packing to bf16.
            cos = jax.lax.broadcast_in_dim(c, x.shape, (0, 2)).astype(x.dtype)
            sin = jax.lax.broadcast_in_dim(s, x.shape, (0, 2)).astype(x.dtype)
            return x * cos + pltpu.roll(x, 64, axis=2) * sin

        qo_ref[rows, :, :] = rotate(q_ref[rows, :, :])
        ko_ref[rows, :, :] = rotate(k_ref[rows, :, :])

    jax.lax.fori_loop(0, q_ref.shape[0] // 8, process_tile, None)


def run(q, k, positions):
    angles = positions.astype(jnp.float32)[:, None] * _signed_frequencies()
    # Let the kernel issue both input transfers together. Otherwise XLA
    # may copy entire operands into VMEM separately before the kernel.
    q = pltpu.with_memory_space_constraint(q, pltpu.HBM)
    k = pltpu.with_memory_space_constraint(k, pltpu.HBM)

    tokens = q.shape[0]
    block = 128 if tokens >= 128 else 64
    q_spec = pl.BlockSpec((block, 32, 128), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block, 8, 128), lambda i: (i, 0, 0))
    angle_spec = pl.BlockSpec((block, 128), lambda i: (i, 0))
    return pl.pallas_call(
        _rope_block,
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        grid=(pl.cdiv(tokens, block),),
        in_specs=(q_spec, k_spec, angle_spec),
        out_specs=(q_spec, k_spec),
        interpret=False if jax.default_backend() == "tpu" else pltpu.InterpretParams(),
    )(q, k, angles)
