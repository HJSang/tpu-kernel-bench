"""Clamped SwiGLU (gpt-oss) as a Pallas TPU kernel.

The interleaved gate/up de-interleave is done on the MXU: each 256-lane chunk of the input is
multiplied by a 0/1 permutation matrix P [256, 256] (P[2j, j] = 1, P[2j+1, 128+j] = 1), which is
exact in bf16 x bf16 -> f32 (one nonzero term per output). The result holds 128 gates in lanes
0..127 and the matching 128 ups in lanes 128..255; the activation is then purely elementwise.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
CH = 256  # input lanes per MXU chunk -> 128 outputs


def _perm_matrix():
    p = np.zeros((CH, CH), np.float32)
    j = np.arange(CH // 2)
    p[2 * j, j] = 1.0
    p[2 * j + 1, CH // 2 + j] = 1.0
    return jnp.asarray(p, jnp.bfloat16)


def _act(r):
    """r: [m, 256] f32, gates in lanes :128, ups in lanes 128:. Returns [m, 128] bf16."""
    g = jnp.minimum(r[:, : CH // 2], LIMIT)
    u = jnp.clip(r[:, CH // 2:], -LIMIT, LIMIT)
    a = (ALPHA * g).astype(jnp.bfloat16).astype(jnp.float32)
    sig = 0.5 * jnp.tanh(0.5 * a) + 0.5
    sig = sig.astype(jnp.bfloat16).astype(jnp.float32)
    glu = (g * sig).astype(jnp.bfloat16).astype(jnp.float32)
    u1 = (u + 1.0).astype(jnp.bfloat16).astype(jnp.float32)
    return (u1 * glu).astype(jnp.bfloat16)


def _kernel(x_ref, p_ref, o_ref, *, sb, nsub, width):
    nfull = width // CH
    rem = width - nfull * CH  # 0 or 128

    def body(s, carry):
        r0 = pl.multiple_of(s * sb, sb) if nsub > 1 else 0
        rows = pl.ds(r0, sb)
        for c in range(nfull):
            x = x_ref[rows, pl.ds(c * CH, CH)]
            r = jnp.dot(x, p_ref[...], preferred_element_type=jnp.float32)
            o_ref[rows, pl.ds(c * (CH // 2), CH // 2)] = _act(r)
        if rem:
            x = x_ref[rows, pl.ds(nfull * CH, rem)]
            r = jnp.dot(x, p_ref[:rem, :], preferred_element_type=jnp.float32)
            o_ref[rows, pl.ds(nfull * (CH // 2), rem // 2)] = _act(r)[:, : rem // 2]
        return carry

    if nsub == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, nsub, body, 0, unroll=True)


def run(gate_up):
    rows, width = gate_up.shape
    assert width % 128 == 0
    out_w = width // 2
    if rows % 256 == 0:
        tm, sb = 256, 128
    elif rows <= 256:
        tm, sb = rows, rows
    else:
        tm, sb = 256, 128  # partial last block handled by Pallas masking
    nsub = tm // sb
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, sb=sb, nsub=nsub, width=width),
        grid=(pl.cdiv(rows, tm),),
        in_specs=[
            pl.BlockSpec((tm, width), lambda i: (i, 0)),
            pl.BlockSpec((CH, CH), lambda i: (0, 0)),
        ],
        out_specs=pl.BlockSpec((tm, out_w), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((rows, out_w), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        **kw,
    )(gate_up, _perm_matrix())
