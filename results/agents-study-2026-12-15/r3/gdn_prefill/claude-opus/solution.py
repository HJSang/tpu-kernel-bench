"""Chunked (C=64) Gated DeltaNet prefill as one Pallas TPU kernel.

Grid (batch, key_head, chunk); each step handles the 3 value heads that share one key head.
The recurrent state for those 3 heads lives in a (128, 384) f32 VMEM scratch across chunks.
f32 matmuls are done as bf16 splits (3 passes; 2 when one operand is an exact bf16 input).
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
C = 64  # chunk length
NEG = -1e30


def _dot(a, b):
    return jnp.dot(a, b, preferred_element_type=F32)


def _split(x):
    hi = x.astype(BF16)
    lo = (x - hi.astype(F32)).astype(BF16)
    return hi, lo


def _mm3(a, b):
    ah, al = _split(a)
    bh, bl = _split(b)
    return _dot(ah, bh) + (_dot(ah, bl) + _dot(al, bh))


def _mm2(a_bf16, b):
    bh, bl = _split(b)
    return _dot(a_bf16, bh) + _dot(a_bf16, bl)


def _kernel(q_ref, k_ref, v_ref, col_ref, row_ref, s0_ref, o_ref, sf_ref, s_scr):
    c = pl.program_id(2)
    nc = pl.num_programs(2)

    @pl.when(c == 0)
    def _():
        for j in range(3):
            s_scr[:, j * 128:(j + 1) * 128] = s0_ref[j]

    qb = q_ref[...]  # [C,128] bf16 raw
    kb = k_ref[...]
    col = col_ref[...]  # [C,8]: beta0..2, G0..2, qn, kn
    row = row_ref[...]  # [8,C]: G0..2, kn, 0...
    qn = col[:, 6:7]
    kn = col[:, 7:8]
    kn_row = row[3:4, :]

    S = s_scr[...]  # [128, 384]
    # exact Gram matrices of the raw bf16 inputs, then normalise
    nt = (((1,), (1,)), ((), ()))
    kk = jax.lax.dot_general(kb, kb, nt, preferred_element_type=F32) * kn * kn_row
    qk = jax.lax.dot_general(qb, kb, nt, preferred_element_type=F32) * qn * kn_row
    qks = _mm2(jnp.concatenate([qb, kb], axis=0), S)  # [2C, 384]
    qs = qks[:C]
    ks = qks[C:]

    ri = jax.lax.broadcasted_iota(jnp.int32, (C, C), 0)
    ci = jax.lax.broadcasted_iota(jnp.int32, (C, C), 1)
    incl = ri >= ci
    strict = ri > ci
    eye = (ri == ci).astype(F32)
    masks = []
    s = 1
    while s < C:
        lg = s.bit_length() - 1
        masks.append(((ri >> (lg + 1)) == (ci >> (lg + 1))) & (((ri >> lg) & 1) == 1)
                     & (((ci >> lg) & 1) == 0))
        s *= 2

    v_all = v_ref[...].astype(F32)  # [C,384]
    us = []
    for j in range(3):
        beta = col[:, j:j + 1]
        G = col[:, 3 + j:4 + j]
        Grow = row[j:j + 1, :]
        Gl = col[C - 1:C, 3 + j:4 + j]  # [1,1]
        decay = jnp.exp(jnp.where(incl, G - Grow, NEG))
        L = jnp.where(strict, (beta * decay) * kk, 0.0)
        A = decay * qk
        # (I + L)^-1 by exact block doubling
        X = eye - jnp.where(masks[0], L, 0.0)
        for m in masks[1:]:
            E = jnp.where(m, L, 0.0)
            X = X - _mm3(X, _mm3(E, X))
        eG = jnp.exp(G)
        sl = slice(j * 128, (j + 1) * 128)
        R = beta * (v_all[:, sl] - (eG * kn) * ks[:, sl])
        U = _mm3(X, R)
        O = (qn * eG) * qs[:, sl] + _mm3(A, U)
        o_ref[:, sl] = O.astype(o_ref.dtype)
        us.append(U * (kn * jnp.exp(Gl - G)))
    kt = kb.astype(F32).T.astype(BF16)  # exact
    upd = _mm2(kt, jnp.concatenate(us, axis=1))  # [128, 384]
    for j in range(3):
        sl = slice(j * 128, (j + 1) * 128)
        Gl = col[C - 1:C, 3 + j:4 + j]
        s_scr[:, sl] = jnp.exp(Gl) * S[:, sl] + upd[:, sl]

    @pl.when(c == nc - 1)
    def _():
        for j in range(3):
            sf_ref[j] = s_scr[:, j * 128:(j + 1) * 128]


def run(q, k, v, beta, g, initial_state):
    B, T = q.shape[:2]
    nch = -(-T // C)
    Tp = nch * C
    pad = Tp - T
    if pad:
        pw = lambda x: jnp.pad(x, [(0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 2))
        q, k, v, beta, g = pw(q), pw(k), pw(v), pw(beta), pw(g)

    qf = q.astype(F32)
    kf = k.astype(F32)
    qn = jax.lax.rsqrt(jnp.sum(qf * qf, -1) + EPS) / math.sqrt(128.0)  # [B,Tp,16]
    kn = jax.lax.rsqrt(jnp.sum(kf * kf, -1) + EPS)
    G = jnp.cumsum(g.astype(F32).reshape(B, nch, C, 48), axis=2)  # [B,nch,C,48]
    G4 = G.reshape(B, Tp, 16, 3)
    b4 = beta.astype(F32).reshape(B, Tp, 16, 3)
    col = jnp.concatenate([b4, G4, qn[..., None], kn[..., None]], axis=-1)  # [B,Tp,16,8]
    col = jnp.transpose(col, (0, 2, 1, 3))  # [B,16,Tp,8]
    Gr = jnp.transpose(G.reshape(B, nch, C, 16, 3), (0, 3, 1, 4, 2))  # [B,16,nch,3,C]
    knr = jnp.transpose(kn.reshape(B, nch, C, 16), (0, 3, 1, 2))[:, :, :, None, :]
    row = jnp.concatenate([Gr, knr, jnp.zeros((B, 16, nch, 4, C), F32)], axis=3)  # [B,16,nch,8,C]

    v3 = v.reshape(B, Tp, 6144)
    s0 = initial_state.astype(F32).reshape(B, 16, 3, 128, 128)

    sq = pl.Squeezed()
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out, sf = pl.pallas_call(
        _kernel,
        grid=(B, 16, nch),
        in_specs=[
            pl.BlockSpec((sq, C, 128), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((sq, C, 128), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((sq, C, 384), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((sq, sq, C, 8), lambda b, h, c: (b, h, c, 0)),
            pl.BlockSpec((sq, sq, sq, 8, C), lambda b, h, c: (b, h, c, 0, 0)),
            pl.BlockSpec((sq, sq, 3, 128, 128), lambda b, h, c: (b, h, 0, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((sq, C, 384), lambda b, h, c: (b, c, h)),
            pl.BlockSpec((sq, sq, 3, 128, 128), lambda b, h, c: (b, h, 0, 0, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((B, Tp, 6144), BF16),
            jax.ShapeDtypeStruct((B, 16, 3, 128, 128), F32),
        ],
        scratch_shapes=[pltpu.VMEM((128, 384), F32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        **kwargs,
    )(q.reshape(B, Tp, 2048), k.reshape(B, Tp, 2048), v3, col, row, s0)
    out = out.reshape(B, Tp, 48, 128)[:, :T]
    return out, sf.reshape(B, 48, 128, 128)
