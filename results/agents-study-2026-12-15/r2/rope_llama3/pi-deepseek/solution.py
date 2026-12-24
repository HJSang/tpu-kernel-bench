"""Llama-3.1 RoPE (split-half rotation, bf16 cos/sin) as one Pallas TPU kernel.

One program handles a block of tokens: it builds the cos/sin table for those
tokens in fp32 (rounded to bf16, exactly like the reference), rotates q and k
there, and stores bf16 results.  The two halves of the head dimension stay
separate values inside the kernel, so no full-width lane shuffles are needed.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0


def _inv_freqs(dim):
    """Float32 Llama-3.1 inverse frequencies, computed the way reference.py does."""
    exponent = np.arange(0, dim, 2, dtype=np.float32) / dim
    inv0 = np.float32(1.0) / (np.asarray(THETA, np.float32) ** exponent)
    wavelength = np.float32(2 * np.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


def _block(t):
    """Tokens per program.  A rank-1 block must be 128-aligned or cover the array."""
    for bt in (128, 512, 1024, 2048):
        if t % bt == 0:
            return bt
    return t


def run(q, k, positions):
    t, hq, d = q.shape
    hk = k.shape[1]
    half = d // 2
    bt = _block(t)
    n = t // bt
    inv = _inv_freqs(d)
    # Per-program copy of the table so the load has a moving window (and is prefetched).
    inv_blocks = np.tile(np.concatenate([inv, inv]), n).astype(np.float32)
    db = pl.Buffered(2)

    def kernel(q_ref, k_ref, pos_ref, inv_ref, qo_ref, ko_ref):
        pos = pos_ref[...].astype(jnp.float32)
        ang = pos[:, None] * inv_ref[...][:half][None, :]
        c = jnp.cos(ang).astype(jnp.bfloat16).astype(jnp.float32)[:, None, :]
        s = jnp.sin(ang).astype(jnp.bfloat16).astype(jnp.float32)[:, None, :]
        for x_ref, o_ref in ((q_ref, qo_ref), (k_ref, ko_ref)):
            x = x_ref[...].astype(jnp.float32)
            a = x[..., :half]
            b = x[..., half:]
            o_ref[...] = jnp.concatenate(
                [(a * c - b * s).astype(jnp.bfloat16),
                 (b * c + a * s).astype(jnp.bfloat16)],
                axis=-1)

    kw = dict(
        grid=(n,),
        in_specs=[pl.BlockSpec((bt, hq, d), lambda i: (i, 0, 0), pipeline_mode=db),
                  pl.BlockSpec((bt, hk, d), lambda i: (i, 0, 0), pipeline_mode=db),
                  pl.BlockSpec((bt,), lambda i: (i,), pipeline_mode=db),
                  pl.BlockSpec((d,), lambda i: (i,), pipeline_mode=db)],
        out_specs=[pl.BlockSpec((bt, hq, d), lambda i: (i, 0, 0), pipeline_mode=db),
                   pl.BlockSpec((bt, hk, d), lambda i: (i, 0, 0), pipeline_mode=db)],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)],
    )
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(kernel, **kw)(q, k, positions, inv_blocks)
