"""DeepSeek-V3 interleaved YaRN RoPE as one Pallas TPU kernel.

q_pe [T,128,64] is viewed lane-dense as [T,64,128] (two heads per 128-lane row). The even/odd
de-interleave is done on the MXU with exact one-hot permutation matrices (bf16 in, single nonzero per
column, so the product is exact), then out = P(x)*cos + Q(x)*sin_signed in float32 and one bf16 round.
cos/sin come from the same plain-JAX float32 formula as the baseline (tiny [T,256] table).
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 10000.0
FACTOR = 40.0
ORIGINAL_CONTEXT = 4096.0


def _correction(rotations):
    return 64.0 * jnp.log(ORIGINAL_CONTEXT / (rotations * 2.0 * jnp.pi)) / (2.0 * jnp.log(THETA))


def _inv_freq(dim):
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    return (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)


def _perm_mats():
    # Lane l of a 128-lane row: head h = l // 64, in-head index i = l % 64.
    # P: out lane h*64 + k        <- in lane h*64 + 2k      (a),  k < 32
    #    out lane h*64 + 32 + k   <- in lane h*64 + 2k + 1  (b)
    # Q: out lane h*64 + k        <- b ; out lane h*64 + 32 + k <- a
    p = np.zeros((128, 128), np.float32)
    q = np.zeros((128, 128), np.float32)
    for h in range(2):
        for k in range(32):
            p[h * 64 + 2 * k, h * 64 + k] = 1
            p[h * 64 + 2 * k + 1, h * 64 + 32 + k] = 1
            q[h * 64 + 2 * k + 1, h * 64 + k] = 1
            q[h * 64 + 2 * k, h * 64 + 32 + k] = 1
    return p, q


def _kernel(q_ref, k_ref, cs3_ref, cs2_ref, m_ref, qo_ref, ko_ref, *, chunk):
    tt = q_ref.shape[0]
    m = m_ref[...]

    def body(c, carry):
        s = pl.multiple_of(c * chunk, chunk)
        x = q_ref[pl.ds(s, chunk)].reshape(chunk * 64, 128)
        y = jnp.dot(x, m, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        y = y.reshape(chunk, 64, 256)
        cs = cs3_ref[pl.ds(s, chunk)]
        out = y[:, :, :128] * cs[:, :, :128] + y[:, :, 128:] * cs[:, :, 128:]
        qo_ref[pl.ds(s, chunk)] = out.astype(qo_ref.dtype)
        return carry

    n = tt // chunk
    if n == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, n, body, 0)

    ky = jnp.dot(k_ref[...], m[:64, :], preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    cs2 = cs2_ref[...]
    ko = ky[:, :128] * cs2[:, :128] + ky[:, 128:] * cs2[:, 128:]
    ko_ref[...] = ko[:, :64].astype(ko_ref.dtype)


def _pick_tt(t):
    if t <= 16:
        return t, t
    if t <= 64:
        return 16, 16
    return 256, 16


def run(q_pe, k_pe, positions):
    t, nh, dim = q_pe.shape
    assert nh == 128 and dim == 64
    inv = _inv_freq(dim)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16)
    sin = jnp.sin(angle).astype(jnp.bfloat16)
    table = jnp.concatenate([cos, cos, cos, cos, -sin, sin, -sin, sin], axis=-1)  # [T,256] bf16
    table3 = table.reshape(t, 1, 256)

    p, q = _perm_mats()
    m = jnp.asarray(np.concatenate([p, q], axis=1), jnp.bfloat16)  # [128,256]

    x3 = q_pe.reshape(t, 64, 128)
    tt, chunk = _pick_tt(t)
    grid = (pl.cdiv(t, tt),)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        functools.partial(_kernel, chunk=chunk),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tt, 64, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((tt, 64), lambda i: (i, 0)),
            pl.BlockSpec((tt, 1, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((tt, 256), lambda i: (i, 0)),
            pl.BlockSpec((128, 256), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tt, 64, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((tt, 64), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((t, 64, 128), q_pe.dtype),
            jax.ShapeDtypeStruct((t, 64), k_pe.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(x3, k_pe, table3, table, m)
    return qo.reshape(t, nh, dim), ko
