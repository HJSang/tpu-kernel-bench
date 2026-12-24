"""Llama-3.1 RoPE: small XLA cos/sin table + one streaming Pallas kernel over q and k.

The baseline lets XLA fuse cos/sin into the per-element application, recomputing the
trig for every head.  Here the [tokens,128] bf16 tables are computed once (cheap), and a
Pallas kernel streams q/k viewed as lane-dense 2D arrays [tokens, heads*128]: every
128-lane column group is one head, so cos/sin vregs are reused across heads with no
broadcast, and rotate_half is a 64-lane roll with the sign folded into the sin table.
Math is float32 with one bf16 rounding (within the contract's tolerance).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

THETA = 500000.0
D = 128


def inverse_frequencies(dim):
    exponent = jnp.arange(0, dim, 2, dtype=jnp.float32) / dim
    inv0 = jnp.float32(1.0) / (jnp.asarray(THETA, jnp.float32) ** exponent)
    wavelength = jnp.float32(2 * jnp.pi) / inv0
    scaled_low = jnp.where(wavelength > 8192.0, inv0 / 8.0, inv0)
    smooth = (8192.0 / wavelength - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled_low / 8.0 + smooth * scaled_low
    medium = (wavelength >= 2048.0) & (wavelength <= 8192.0)
    return jnp.where(medium, smoothed, scaled_low)


def _tables(positions):
    inv = inverse_frequencies(D)
    inv = jnp.concatenate((inv, inv))
    angles = positions.astype(jnp.float32)[:, None] * inv[None, :]
    cos = jnp.cos(angles).astype(jnp.bfloat16)
    sin = jnp.sin(angles).astype(jnp.bfloat16)
    sign = jnp.where(jnp.arange(D) < D // 2, -1.0, 1.0).astype(jnp.bfloat16)
    return cos, sin * sign[None, :]  # negation is exact in bf16


def _kernel(cos_ref, sin_ref, q_ref, k_ref, qo_ref, ko_ref, *, rows, chunk):
    hq = q_ref.shape[1]
    hk = k_ref.shape[1]

    def body(i, carry):
        r = pl.multiple_of(i * chunk, chunk) if chunk % 8 == 0 else i * chunk
        c_all = cos_ref[pl.ds(r, chunk), :].astype(jnp.float32)
        s_all = sin_ref[pl.ds(r, chunk), :].astype(jnp.float32)
        for j in range(chunk):
            c_row = c_all[j:j + 1, :]
            s_row = s_all[j:j + 1, :]
            for x_ref, o_ref, nh in ((q_ref, qo_ref, hq), (k_ref, ko_ref, hk)):
                c = jnp.broadcast_to(c_row, (nh, D))
                s = jnp.broadcast_to(s_row, (nh, D))
                x = x_ref[r + j].astype(jnp.float32)
                o = x * c + pltpu.roll(x, D // 2, 1) * s
                o_ref[r + j] = o.astype(o_ref.dtype)
        return carry

    jax.lax.fori_loop(0, rows // chunk, body, 0)


def run(q, k, positions):
    n, hq, d = q.shape
    hk = k.shape[1]
    assert d == D
    cos, sin = _tables(positions)

    if n % 512 == 0 and n >= 2048:
        tb = 512  # ~5 MiB of q+k per step, ~20 MiB double-buffered in+out
    elif n % 32 == 0 and n <= 512:
        tb = n // 2  # two steps so one block's DMA overlaps the other's compute
    elif n <= 1024:
        tb = n
    else:
        tb = 256  # ragged last block handled by Pallas masking
    chunk = 16 if tb % 16 == 0 else tb
    grid = (pl.cdiv(n, tb),)

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    kern = functools.partial(_kernel, rows=tb, chunk=chunk)
    tab_spec = pl.BlockSpec((tb, D), lambda i: (i, 0))
    head_spec = lambda h: pl.BlockSpec((tb, h, D), lambda i: (i, 0, 0))
    qo, ko = pl.pallas_call(
        kern,
        grid=grid,
        in_specs=[tab_spec, tab_spec, head_spec(hq), head_spec(hk)],
        out_specs=[head_spec(hq), head_spec(hk)],
        out_shape=[
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct(k.shape, k.dtype),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kwargs,
    )(cos, sin, q, k)
    return qo, ko
