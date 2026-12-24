"""Chunked (WY / chunk-C) Gated DeltaNet prefill as one Pallas TPU kernel.

Grid (batch, key_head, chunk): each step handles the 3 value heads sharing one key/query head for
one chunk of C tokens; the float32 state lives in the resident final-state output block across the
sequential chunk axis.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
F32 = jnp.float32
BF16 = jnp.bfloat16
HIGHEST = jax.lax.Precision.HIGHEST
GROUP = 3


def _dot(a, b):
    return jnp.dot(a, b, precision=HIGHEST, preferred_element_type=F32)


def _dot_nt(a, b):  # a @ b.T
    return jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), precision=HIGHEST,
                               preferred_element_type=F32)


def _dot_tn(a, b):  # a.T @ b
    return jax.lax.dot_general(a, b, (((0,), (0,)), ((), ())), precision=HIGHEST,
                               preferred_element_type=F32)


def _kernel(q_ref, k_ref, v_ref, gc_ref, bc_ref, gr_ref, s0_ref, o_ref, s_ref, *, C, D):
    c = pl.program_id(2)

    @pl.when(c == 0)
    def _():
        s_ref[...] = s0_ref[...]

    q = q_ref[0, 0].astype(F32)
    k = k_ref[0, 0].astype(F32)
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + EPS) * F32(1.0 / math.sqrt(D))
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + EPS)

    qkk = _dot_nt(jnp.concatenate([k, q], axis=0), k)  # [2C, C]
    kk = qkk[:C]
    qk = qkk[C:]
    row = jax.lax.broadcasted_iota(jnp.int32, (C, C), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (C, C), 1)
    lower = row >= col
    strict = row > col
    eye = (row == col).astype(F32)

    for j in range(GROUP):
        v = v_ref[0, j].astype(F32)          # [C, D]
        gcol = gc_ref[0, j]                   # [C, 1] cumulative log decay within chunk
        bcol = bc_ref[0, j]                   # [C, 1]
        grow = gr_ref[0, 0, 0, pl.ds(j, 1), :]  # [1, C]
        glast = gcol[C - 1:C, :]              # [1, 1]

        diff = jnp.where(lower, gcol - grow, 0.0)
        decay = jnp.where(lower, jnp.exp(diff), 0.0)   # exp(G_i - G_j), i >= j
        a = jnp.where(strict, bcol * kk * decay, 0.0)

        # T = (I + A)^-1 = (I - A)(I + A^2)(I + A^4)... (A strictly lower, nilpotent)
        t = eye - a
        p = a
        n = 2
        while n < C:
            p = _dot(p, p)
            t = _dot(t, eye + p)
            n *= 2

        eg = jnp.exp(gcol)                    # [C, 1]
        wu = _dot(t, jnp.concatenate([k * (bcol * eg), v * bcol], axis=1))  # [C, 2D]
        w = wu[:, :D]
        u = wu[:, D:]
        s = s_ref[0, j]                       # [D, D]
        ws = _dot(jnp.concatenate([w, q * eg], axis=0), s)  # [2C, D]
        vnew = u - ws[:C]
        o = ws[C:] + _dot(qk * decay, vnew)
        o_ref[0, j] = o.astype(o_ref.dtype)
        kd = k * jnp.exp(glast - gcol)
        s_ref[0, j] = jnp.exp(glast) * s + _dot_tn(kd, vnew)


@functools.partial(jax.jit, static_argnames=("chunk",))
def _gdn(q, k, v, beta, g, initial_state, chunk):
    B, T, HK, D = q.shape
    H = v.shape[2]
    C = chunk
    Tp = ((T + C - 1) // C) * C
    nc = Tp // C
    if Tp != T:
        pad = ((0, 0), (0, Tp - T))
        q = jnp.pad(q, pad + ((0, 0), (0, 0)))
        k = jnp.pad(k, pad + ((0, 0), (0, 0)))
        v = jnp.pad(v, pad + ((0, 0), (0, 0)))
        beta = jnp.pad(beta, pad + ((0, 0),))
        g = jnp.pad(g, pad + ((0, 0),))

    qt = jnp.swapaxes(q, 1, 2)                       # [B, HK, Tp, D]
    kt = jnp.swapaxes(k, 1, 2)
    vt = jnp.swapaxes(v, 1, 2)                       # [B, H, Tp, D]
    gc = jnp.cumsum(jnp.swapaxes(g, 1, 2).reshape(B, H, nc, C), axis=-1)  # [B, H, nc, C]
    gcol = gc.reshape(B, H, Tp, 1)
    bcol = jnp.swapaxes(beta, 1, 2).reshape(B, H, Tp, 1)
    grow = jnp.transpose(gc.reshape(B, HK, GROUP, nc, C), (0, 1, 3, 2, 4))  # [B, HK, nc, 3, C]

    kernel = functools.partial(_kernel, C=C, D=D)
    interpret = None if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    out, final_state = pl.pallas_call(
        kernel,
        grid=(B, HK, nc),
        in_specs=[
            pl.BlockSpec((1, 1, C, D), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, 1, C, D), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, GROUP, C, D), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, GROUP, C, 1), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, GROUP, C, 1), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, 1, 1, GROUP, C), lambda b, h, c: (b, h, c, 0, 0)),
            pl.BlockSpec((1, GROUP, D, D), lambda b, h, c: (b, h, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((1, GROUP, C, D), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((1, GROUP, D, D), lambda b, h, c: (b, h, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((B, H, Tp, D), BF16),
            jax.ShapeDtypeStruct((B, H, D, D), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        interpret=interpret,
    )(qt, kt, vt, gcol, bcol, grow, initial_state)
    out = jnp.swapaxes(out, 1, 2)[:, :T]
    return out, final_state


def run(q, k, v, beta, g, initial_state):
    return _gdn(q, k, v, beta.astype(F32), g.astype(F32), initial_state.astype(F32), chunk=64)
