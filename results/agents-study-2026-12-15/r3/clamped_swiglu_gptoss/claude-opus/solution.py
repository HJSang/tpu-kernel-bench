"""gpt-oss clamped SwiGLU: Pallas TPU kernel, lane de-interleave on the MXU.

Each 256-lane chunk of the interleaved input is multiplied by a fixed 0/1 permutation
matrix (bf16 x bf16 -> f32, exact) giving [gate(128) | up(128)]; the activation is then
computed elementwise in f32 and written as 128 aligned output lanes.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

ALPHA = 1.702
LIMIT = 7.0
D_IN = 5760
D_OUT = 2880
CH = 256  # input lanes per chunk


def _perm():
    p = np.zeros((CH, CH), np.float32)
    j = np.arange(CH // 2)
    p[2 * j, j] = 1.0
    p[2 * j + 1, CH // 2 + j] = 1.0
    return jnp.asarray(p, jnp.bfloat16)


def _act(gu, n):
    # gu: [rs, 256] f32 = [gate | up]; n = number of valid output lanes
    g = gu[:, :n]
    u = gu[:, CH // 2:CH // 2 + n]
    g = jnp.minimum(g, LIMIT)
    u = jnp.clip(u, -LIMIT, LIMIT)
    sig = 0.5 + 0.5 * jnp.tanh((0.5 * ALPHA) * g)
    return ((u + 1.0) * (g * sig)).astype(jnp.bfloat16)


def _kernel(p_ref, x_ref, o_ref, *, rs, nsub):
    p = p_ref[...]
    nfull = D_IN // CH  # 22
    rem = D_IN - nfull * CH  # 128

    def body(r, carry):
        r0 = pl.multiple_of(r * rs, rs) if nsub > 1 else 0
        rows = pl.ds(r0, rs)
        for k in range(nfull):
            x = x_ref[rows, k * CH:(k + 1) * CH]
            gu = jnp.dot(x, p, preferred_element_type=jnp.float32)
            o_ref[rows, k * (CH // 2):(k + 1) * (CH // 2)] = _act(gu, CH // 2)
        if rem:
            x = x_ref[rows, nfull * CH:D_IN]
            gu = jnp.dot(x, p[:rem, :], preferred_element_type=jnp.float32)
            o_ref[rows, nfull * (CH // 2):D_OUT] = _act(gu, rem // 2)
        return carry

    if nsub == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, nsub, body, 0)


def run(gate_up):
    rows = gate_up.shape[0]
    if rows % 8 == 0 and rows >= 256:
        tm = 512 if rows % 512 == 0 and rows >= 4096 else 256
        if rows % tm:
            tm = 256 if rows % 256 == 0 else rows
    else:
        tm = rows
    if tm % 128 == 0:
        rs = 128
    else:
        rs = tm
    nsub = tm // rs
    grid = (pl.cdiv(rows, tm),)
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        functools.partial(_kernel, rs=rs, nsub=nsub),
        out_shape=jax.ShapeDtypeStruct((rows, D_OUT), jnp.bfloat16),
        grid=grid,
        in_specs=[pl.BlockSpec((CH, CH), lambda i: (0, 0)),
                  pl.BlockSpec((tm, D_IN), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((tm, D_OUT), lambda i: (i, 0)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel",),
            vmem_limit_bytes=48 * 1024 * 1024),
        **kw,
    )(_perm(), gate_up)
