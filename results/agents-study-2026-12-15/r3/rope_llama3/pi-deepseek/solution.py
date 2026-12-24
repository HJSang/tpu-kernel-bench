"""Llama-3.1 RoPE: one fused Pallas TPU kernel for q and k.

The inverse-frequency table (float32, exactly the reference's values) is a host-side constant.
Per program (one block of tokens) the kernel
  * loads the token positions and forms angles = pos * inv in float32 on a [tokens, 64] tile,
  * evaluates cos/sin once per (token, frequency) -- not once per (token, head, freq) -- and
    rounds them to bf16 like the eager reference,
  * streams the q and k tiles and applies the split-half rotation in bf16, which reproduces the
    reference's eager bf16 products bit for bit,
  * writes q_out and k_out, so both outputs come from a single kernel.
Shapes that do not tile (e.g. 37 tokens) fall back to a plain JAX version of the same math.
"""
import math

import numpy as np
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0
HALF = 64


def _inv_table(dim=128):
    """float32 Llama-3 scaled inverse frequencies, computed like reference.inverse_frequencies."""
    exponent = np.arange(0, dim, 2, dtype=np.float32) / dim
    inv0 = np.float32(1.0) / (np.asarray(THETA, np.float32) ** exponent)
    wavelength = np.float32(2 * math.pi) / inv0
    scaled_low = np.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return np.where(medium, smoothed, scaled_low).astype(np.float32)


INV = _inv_table()


def _cs_tables(pos_ref, inv_ref, bt):
    inv = jnp.reshape(inv_ref[...], (1, HALF))
    p = jnp.reshape(pos_ref[...], (bt, 1)).astype(jnp.float32)
    ang = p * inv
    s = jnp.sin(ang).astype(jnp.bfloat16)
    c = jnp.cos(ang).astype(jnp.bfloat16)
    return c, s, jnp.negative(s)


def _rotate_tile(x_ref, out_ref, c, s, sn, bt, heads):
    # cos/sin are identical in both halves, so out[:, :64] = lo*c + hi*(-s) and
    # out[:, 64:] = hi*c + lo*s.  Each is one multiply plus one add (an FMA on the VPU).
    for h in range(heads):
        lo = x_ref[:, h, 0:HALF][...]
        hi = x_ref[:, h, HALF:2 * HALF][...]
        out_ref[:, h, 0:HALF] = lo * c + hi * sn
        out_ref[:, h, HALF:2 * HALF] = hi * c + lo * s


def _kernel(inv_ref, pos_ref, q_ref, k_ref, qo_ref, ko_ref, bt, hq, hk):
    c, s, sn = _cs_tables(pos_ref, inv_ref, bt)
    _rotate_tile(q_ref, qo_ref, c, s, sn, bt, hq)
    _rotate_tile(k_ref, ko_ref, c, s, sn, bt, hk)


def _pallas(q, k, positions, bt):
    t, hq, d = q.shape
    hk = k.shape[1]
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()

    def body(inv_ref, pos_ref, q_ref, k_ref, qo_ref, ko_ref):
        _kernel(inv_ref, pos_ref, q_ref, k_ref, qo_ref, ko_ref, bt, hq, hk)

    return pl.pallas_call(
        body,
        grid=(t // bt,),
        in_specs=[
            pl.BlockSpec((HALF,), lambda i: (0,)),
            pl.BlockSpec((bt,), lambda i: (i,)),
            pl.BlockSpec((bt, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((bt, hk, d), lambda i: (i, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bt, hq, d), lambda i: (i, 0, 0)),
            pl.BlockSpec((bt, hk, d), lambda i: (i, 0, 0)),
        ],
        out_shape=[jax.ShapeDtypeStruct(q.shape, q.dtype),
                   jax.ShapeDtypeStruct(k.shape, k.dtype)],
        **kw,
    )(jnp.asarray(INV), positions, q, k)


def _plain(q, k, positions):
    freqs = positions.astype(jnp.float32)[:, None] * jnp.asarray(INV)[None, :]
    c0 = jnp.cos(freqs).astype(jnp.bfloat16)
    s0 = jnp.sin(freqs).astype(jnp.bfloat16)
    c = jnp.concatenate([c0, c0], axis=-1)[:, None, :]
    s = jnp.concatenate([s0, s0], axis=-1)[:, None, :]

    def rot(x):
        return jnp.concatenate([-x[..., HALF:], x[..., :HALF]], axis=-1)

    return q * c + rot(q) * s, k * c + rot(k) * s


def run(q, k, positions):
    t = q.shape[0]
    if t % 128 == 0:
        return _pallas(q, k, positions, 128)
    if t % 64 == 0:
        return _pallas(q, k, positions, 64)
    return _plain(q, k, positions)
