"""DeepSeek-V3 interleaved YaRN RoPE as one Pallas TPU kernel.

q_pe [T,128,64] is viewed as [T,64,128] (two heads per 128-lane row).  The even/odd de-interleave is an
exact bf16 permutation matmul on the MXU: x @ [P | Q] gives y = [a0 b0 a1 b1] and z = [-b0 a0 -b1 a1]
(32 lanes each), so out = y*[cos]*4 + z*[sin]*4.  cos/sin are computed by XLA exactly as in the baseline
(float32 angles, bf16 cast) and handed to the kernel as one small [T,256] bf16 array.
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


def _cos_sin(positions, dim):
    j = jnp.arange(dim // 2, dtype=jnp.float32)
    pos_freqs = THETA ** (2.0 * j / dim)
    low = jnp.maximum(jnp.floor(_correction(32.0)), 0.0)
    high = jnp.minimum(jnp.ceil(_correction(1.0)), dim - 1.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    inv = (1.0 / (FACTOR * pos_freqs)) * ramp + (1.0 / pos_freqs) * (1.0 - ramp)
    angle = positions.astype(jnp.float32)[:, None] * inv[None, :]
    return jnp.cos(angle).astype(jnp.bfloat16), jnp.sin(angle).astype(jnp.bfloat16)


def _perm_matrix():
    """[128, 256] bf16: columns 0..127 -> [a0 b0 a1 b1], columns 128..255 -> [-b0 a0 -b1 a1]."""
    m = np.zeros((128, 256), np.float32)
    for o in range(128):
        h, w = divmod(o, 64)
        if w < 32:
            m[h * 64 + 2 * w, o] = 1.0          # a
            m[h * 64 + 2 * w + 1, 128 + o] = -1.0  # -b
        else:
            m[h * 64 + 2 * (w - 32) + 1, o] = 1.0  # b
            m[h * 64 + 2 * (w - 32), 128 + o] = 1.0  # a
    return jnp.asarray(m, jnp.bfloat16)


def _kernel(m_ref, cs_ref, q_ref, k_ref, qo_ref, ko_ref, *, tb, chunk):
    m = m_ref[...]

    def body(c, carry):
        s = pl.multiple_of(c * chunk, chunk)
        x = q_ref[pl.ds(s, chunk)]                       # (chunk, 64, 128) bf16
        y = jnp.dot(x.reshape(chunk * 64, 128), m, preferred_element_type=jnp.float32)
        y = y.reshape(chunk, 64, 256)
        cs = cs_ref[pl.ds(s, chunk), :].astype(jnp.float32)  # (chunk, 256)
        cos = cs[:, None, :128]
        sin = cs[:, None, 128:]
        out = y[:, :, :128] * cos + y[:, :, 128:] * sin
        qo_ref[pl.ds(s, chunk)] = out.astype(qo_ref.dtype)
        return carry

    jax.lax.fori_loop(0, tb // chunk, body, 0, unroll=True if tb // chunk <= 4 else 2)

    cs = cs_ref[...].astype(jnp.float32)
    yk = jnp.dot(k_ref[...], m[:64, :], preferred_element_type=jnp.float32)  # (tb, 256)
    outk = yk[:, :64] * cs[:, :64] + yk[:, 128:192] * cs[:, 128:192]
    ko_ref[...] = outk.astype(ko_ref.dtype)


def run(q_pe, k_pe, positions):
    T, H, D = q_pe.shape
    assert H == 128 and D == 64
    cos, sin = _cos_sin(positions, D)
    cs = jnp.concatenate([jnp.tile(cos, (1, 4)), jnp.tile(sin, (1, 4))], axis=-1)  # (T, 256) bf16

    if T >= 2048:
        tb, chunk = 256, 16
    elif T >= 64:
        tb, chunk = 16, 8
    elif T >= 16:
        tb, chunk = 8, 8
    else:
        tb, chunk = T, T
    grid = (pl.cdiv(T, tb),)

    q3 = q_pe.reshape(T, 64, 128)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    qo, ko = pl.pallas_call(
        functools.partial(_kernel, tb=tb, chunk=chunk),
        grid=grid,
        in_specs=[
            pl.BlockSpec((128, 256), lambda i: (0, 0)),
            pl.BlockSpec((tb, 256), lambda i: (i, 0)),
            pl.BlockSpec((tb, 64, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 64), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, 64, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((tb, 64), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((T, 64, 128), q_pe.dtype),
            jax.ShapeDtypeStruct((T, 64), k_pe.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",), vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(_perm_matrix(), cs, q3, k_pe)
    return qo.reshape(T, H, D), ko
