"""DeepSeek-V3 interleaved YaRN RoPE as one Pallas TPU kernel.

q_pe is processed in its native [T,128,64] layout (no relayout copies). Each 64-wide head row goes
through one exact bf16 permutation matmul on the MXU giving [a, b, -b, a]; multiply by
[cos, cos, sin, sin], add a 64-lane roll of itself, keep the first 64 lanes, cast to bf16.
cos/sin per token are computed by a tiny XLA fusion (float32 angles, bf16-rounded like HF).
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
DIM = 64
HALF = 32


def _inv_freq():
    def corr(rot):
        return 64.0 * np.log(ORIGINAL_CONTEXT / (rot * 2.0 * np.pi)) / (2.0 * np.log(THETA))

    j = np.arange(HALF, dtype=np.float32)
    pos_freqs = np.power(np.float32(THETA), 2.0 * j / np.float32(DIM)).astype(np.float32)
    low = max(np.floor(corr(32.0)), 0.0)
    high = min(np.ceil(corr(1.0)), DIM - 1.0)
    ramp = np.clip((j - np.float32(low)) / np.float32(high - low), 0.0, 1.0).astype(np.float32)
    extra = (1.0 / pos_freqs).astype(np.float32)
    inter = (1.0 / (np.float32(FACTOR) * pos_freqs)).astype(np.float32)
    return (inter * ramp + extra * (1.0 - ramp)).astype(np.float32)


def _perm_mat():
    # x row [64 interleaved] @ P -> [a(32), b(32), -b(32), a(32)]
    p = np.zeros((64, 128), np.float32)
    for j in range(HALF):
        p[2 * j, j] = 1.0
        p[2 * j + 1, HALF + j] = 1.0
        p[2 * j + 1, 2 * HALF + j] = -1.0
        p[2 * j, 3 * HALF + j] = 1.0
    return p


def _rot(x, p, cs):
    # x (r, 64) bf16, cs (r, 128) f32 [cos, cos, sin, sin]; returns (r, 64) f32
    y = jnp.dot(x, p, preferred_element_type=jnp.float32)  # exact permutation
    z = y * cs  # [a c, b c, -b s, a s]
    return (z + pltpu.roll(z, 64, 1))[:, :64]


def _kernel(cs_ref, q_ref, k_ref, p_ref, qo_ref, ko_ref, *, tt, ch):
    p = p_ref[...]

    def do_chunk(start, n):
        cs = cs_ref[pl.ds(start, n), :]  # (n, 128)
        csb = jnp.broadcast_to(cs[:, None, :], (n, 128, 128)).reshape(n * 128, 128)
        x = q_ref[pl.ds(start, n)].reshape(n * 128, 64)
        out = _rot(x, p, csb)
        qo_ref[pl.ds(start, n)] = out.reshape(n, 128, 64).astype(qo_ref.dtype)

    nfull = tt // ch
    rem = tt - nfull * ch
    if nfull == 1:
        do_chunk(0, ch)
    elif nfull > 1:
        def body(i, carry):
            do_chunk(pl.multiple_of(i * ch, ch), ch)
            return carry

        jax.lax.fori_loop(0, nfull, body, 0)
    if rem:
        do_chunk(nfull * ch, rem)

    ko_ref[...] = _rot(k_ref[...], p, cs_ref[...]).astype(ko_ref.dtype)


def run(q_pe, k_pe, positions):
    t = q_pe.shape[0]
    inv = jnp.asarray(_inv_freq())
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.cos(angle).astype(jnp.bfloat16).astype(jnp.float32)
    sin = jnp.sin(angle).astype(jnp.bfloat16).astype(jnp.float32)
    cs = jnp.concatenate([cos, cos, sin, sin], axis=-1)  # (t, 128)
    p = jnp.asarray(_perm_mat(), jnp.bfloat16)

    if t >= 1024 and t % 64 == 0:
        tt = 64
    elif t % 16 == 0 and t >= 32:
        tt = 16
    else:
        tt = t
    ch = 8
    grid = (t // tt,)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    qo, ko = pl.pallas_call(
        functools.partial(_kernel, tt=tt, ch=ch),
        grid=grid,
        in_specs=[
            pl.BlockSpec((tt, 128), lambda i: (i, 0)),
            pl.BlockSpec((tt, 128, 64), lambda i: (i, 0, 0)),
            pl.BlockSpec((tt, 64), lambda i: (i, 0)),
            pl.BlockSpec((64, 128), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tt, 128, 64), lambda i: (i, 0, 0)),
            pl.BlockSpec((tt, 64), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct(q_pe.shape, q_pe.dtype),
            jax.ShapeDtypeStruct(k_pe.shape, k_pe.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(cs, q_pe, k_pe, p)
    return qo, ko
