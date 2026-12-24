"""Split-half Llama 3.1 RoPE for TPU."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


def _signed_frequencies():
    # Only the model frequencies are constant. Compute them at trace time.
    exponent = np.arange(64, dtype=np.float32) / np.float32(64)
    base = np.float32(1) / (np.float32(500000) ** exponent)
    wavelength = np.float32(2 * np.pi) / base
    smooth = (8192 / wavelength - 1) / 3
    middle = (1 - smooth) * (base / 8) + smooth * base
    inv = np.where(wavelength < 2048, base,
                   np.where(wavelength > 8192, base / 8, middle))
    # cos is even and sin is odd. Put the minus sign for the first half
    # here so swapping halves takes just a lane rotation on each head.
    return np.concatenate((-inv, inv))[None, :]


def _rope(q_ref, k_ref, pos_ref, inv_ref, qo_ref, ko_ref):
    angles = pos_ref[...].astype(jnp.float32)[:, None] * inv_ref[...]
    cos = jnp.cos(angles).astype(jnp.bfloat16)[:, None, :]
    sin = jnp.sin(angles).astype(jnp.bfloat16)[:, None, :]

    def rotate(x):
        swapped = pltpu.roll(x, shift=64, axis=2)
        return x * cos + swapped * sin

    qo_ref[...] = rotate(q_ref[...])
    ko_ref[...] = rotate(k_ref[...])


def run(q, k, positions):
    tokens = q.shape[0]
    block = min(128, tokens)
    q_spec = pl.BlockSpec((block, 32, 128), lambda i: (i, 0, 0))
    k_spec = pl.BlockSpec((block, 8, 128), lambda i: (i, 0, 0))
    pos_spec = pl.BlockSpec((block,), lambda i: (i,))
    inv_spec = pl.BlockSpec((1, 128), lambda i: (0, 0))

    # Let the kernel pipeline all input transfers together, including K
    # which would otherwise fit in VMEM as a separate whole-array copy.
    def hbm(x):
        return pltpu.with_memory_space_constraint(x, pltpu.HBM)

    inv = jnp.asarray(_signed_frequencies())
    kernel = pl.pallas_call(
        _rope,
        grid=(pl.cdiv(tokens, block),),
        in_specs=(q_spec, k_spec, pos_spec, inv_spec),
        out_specs=(q_spec, k_spec),
        out_shape=(jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)),
        interpret=pltpu.InterpretParams() if jax.default_backend() != "tpu" else False,
    )
    return kernel(hbm(q), hbm(k), hbm(positions), hbm(inv))
