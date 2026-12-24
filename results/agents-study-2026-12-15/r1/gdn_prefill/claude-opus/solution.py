"""Chunked (WY / UT-transform) Gated DeltaNet prefill as one fused Pallas TPU kernel.

Grid (batch, key_head, chunk). Each step handles one key head and its three value heads
(repeat-interleave grouping: value heads 3h..3h+2 are contiguous columns of v reshaped to
[B, T, 48*128]). The recurrent state lives in a VMEM scratch across the sequential chunk axis.
All arithmetic is float32 (HIGHEST-precision matmuls).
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
HI = jax.lax.Precision.HIGHEST
NK, NV, D = 16, 48, 128
G = NV // NK  # 3


def _dot(a, b):
    return jnp.dot(a, b, precision=HI, preferred_element_type=F32)


def _dot_nt(a, b):  # a @ b.T
    return jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), precision=HI,
                               preferred_element_type=F32)


def _kernel(q_ref, k_ref, v_ref, b_ref, gc_ref, gr_ref, s0_ref, o_ref, sf_ref, st_ref, *, C, n_sq):
    c = pl.program_id(2)

    @pl.when(c == 0)
    def _():
        st_ref[...] = s0_ref[...]

    q = q_ref[...].astype(F32)
    k = k_ref[...].astype(F32)
    q = q * (jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + EPS) * (1.0 / math.sqrt(D)))
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + EPS)
    kk = _dot_nt(k, k)  # (C, C)
    qk = _dot_nt(q, k)  # (C, C)
    kt = k.T  # (D, C)

    row = jax.lax.broadcasted_iota(jnp.int32, (C, C), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (C, C), 1)
    lower_incl = row >= col
    strict = row > col
    eye = (row == col).astype(F32)

    gc_all = gc_ref[...]  # (C, G) cumulative log-decay within chunk
    gr_all = gr_ref[...]  # (G, C)
    b_all = b_ref[...]    # (C, G)

    outs = []
    for j in range(G):
        gc = gc_all[:, j:j + 1]       # (C, 1)
        gr = gr_all[j:j + 1, :]       # (1, C)
        bj = b_all[:, j:j + 1]        # (C, 1)
        glast = gr[:, C - 1:C]        # (1, 1)
        dmat = jnp.exp(jnp.where(lower_incl, gc - gr, -jnp.inf))  # (C, C)
        lmat = jnp.where(strict, (bj * dmat) * kk, 0.0)
        # (I + L)^-1 = (I - L)(I + L^2)(I + L^4)...  (L nilpotent)
        tinv = eye - lmat
        p = lmat
        for _ in range(n_sq):
            p = _dot(p, p)
            tinv = tinv + _dot(tinv, p)
        vj = v_ref[:, j * D:(j + 1) * D].astype(F32)
        rhs = jnp.concatenate([k * (bj * jnp.exp(gc)), vj * bj], axis=1)  # (C, 2D)
        wu = _dot(tinv, rhs)
        w = wu[:, :D]
        u_t = wu[:, D:]
        s0 = st_ref[j]
        u = u_t - _dot(w, s0)
        o = _dot(q * jnp.exp(gc), s0) + _dot(qk * dmat, u)
        outs.append(o)
        st_ref[j] = jnp.exp(glast) * s0 + _dot(kt * jnp.exp(glast - gr), u)

    o_ref[...] = jnp.concatenate(outs, axis=1).astype(o_ref.dtype)

    @pl.when(c == pl.num_programs(2) - 1)
    def _():
        sf_ref[...] = st_ref[...]


def run(q, k, v, beta, g, initial_state):
    B, T = q.shape[0], q.shape[1]
    C = 64 if T >= 64 else max(8, -(-T // 8) * 8)
    Tp = -(-T // C) * C
    NC = Tp // C
    n_sq = max(0, (C - 1).bit_length() - 1)  # need L^(2^n) up to 2^n >= C/2... nilpotency C

    beta = beta.astype(F32)
    g = g.astype(F32)
    if Tp != T:
        pad = ((0, 0), (0, Tp - T), (0, 0), (0, 0))
        q = jnp.pad(q, pad)
        k = jnp.pad(k, pad)
        v = jnp.pad(v, pad)
        beta = jnp.pad(beta, pad[:3])
        g = jnp.pad(g, pad[:3])

    qr = q.reshape(B, Tp, NK * D)
    kr = k.reshape(B, Tp, NK * D)
    vr = v.reshape(B, Tp, NV * D)
    # cumulative log decay within each chunk; layouts [B, NK, NC, C, G] and [B, NK, NC, G, C]
    gch = jnp.cumsum(g.reshape(B, NC, C, NK, G), axis=2)
    gcol = jnp.transpose(gch, (0, 3, 1, 2, 4))
    grow = jnp.transpose(gch, (0, 3, 1, 4, 2))
    bcol = jnp.transpose(beta.reshape(B, NC, C, NK, G), (0, 3, 1, 2, 4))
    s0 = initial_state.astype(F32).reshape(B, NK, G, D, D)

    kernel = functools.partial(_kernel, C=C, n_sq=n_sq)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out, sf = pl.pallas_call(
        kernel,
        grid=(B, NK, NC),
        in_specs=[
            pl.BlockSpec((None, C, D), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((None, C, D), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((None, C, G * D), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((None, None, None, C, G), lambda b, h, c: (b, h, c, 0, 0)),
            pl.BlockSpec((None, None, None, C, G), lambda b, h, c: (b, h, c, 0, 0)),
            pl.BlockSpec((None, None, None, G, C), lambda b, h, c: (b, h, c, 0, 0)),
            pl.BlockSpec((None, None, G, D, D), lambda b, h, c: (b, h, 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((None, C, G * D), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((None, None, G, D, D), lambda b, h, c: (b, h, 0, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((B, Tp, NV * D), BF16),
            jax.ShapeDtypeStruct((B, NK, G, D, D), F32),
        ],
        scratch_shapes=[pltpu.VMEM((G, D, D), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        **extra,
    )(qr, kr, vr, bcol, gcol, grow, s0)

    out = out.reshape(B, Tp, NV, D)[:, :T]
    return out, sf.reshape(B, NV, D, D)
