"""Pallas TPU kernel for the DeepSeek-V3 noaux_tc sigmoid grouped top-k router.

One program handles R rows: sigmoid + correction bias, per-group top-2 (group
scores), the four best groups, then 8 stable max-extractions over the 256
columns, masked to the eligible groups.  Every reduction runs along the minor
(tile-lane) axis; stable ties come from a min over the column index.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NCOL = 256
NGRP = 8
GSZ = 32
TOPK = 8
NEG = -jnp.inf

def _pick_rows(tokens):
    for r in (256, 128, 64, 32, 8):
        if tokens % r == 0:
            return r, tokens // r
    return 128, -(-tokens // 128)


def _body(x_ref, b_ref, ids_ref, w_ref, rows):
    x = x_ref[...]                                   # [R, 256]
    b = b_ref[...]                                   # [256]
    s = jax.nn.sigmoid(x)
    c = s + b
    c3 = jnp.reshape(c, (rows, NGRP, GSZ))

    i32 = jnp.arange(GSZ, dtype=jnp.int32)
    i8 = jnp.arange(NGRP, dtype=jnp.int32)
    flat = jnp.arange(NCOL, dtype=jnp.int32)
    gidx = flat // GSZ                                             # [256] group of a column

    # per-group top-2, summed (stable: the second max skips the first occurrence)
    m1 = jnp.max(c3, axis=2)                                      # [R, 8]
    j1 = jnp.min(jnp.where(c3 == m1[:, :, None], i32, GSZ), axis=2)
    m2 = jnp.max(jnp.where(i32[None, None, :] == j1[:, :, None], NEG, c3), axis=2)
    gs = m1 + m2

    # the four largest group scores
    cur = gs
    g0 = jnp.min(jnp.where(cur == jnp.max(cur, axis=1)[:, None], i8, NGRP), axis=1)
    cur = jnp.where(i8[None, :] == g0[:, None], NEG, cur)
    g1 = jnp.min(jnp.where(cur == jnp.max(cur, axis=1)[:, None], i8, NGRP), axis=1)
    cur = jnp.where(i8[None, :] == g1[:, None], NEG, cur)
    g2 = jnp.min(jnp.where(cur == jnp.max(cur, axis=1)[:, None], i8, NGRP), axis=1)
    cur = jnp.where(i8[None, :] == g2[:, None], NEG, cur)
    g3 = jnp.min(jnp.where(cur == jnp.max(cur, axis=1)[:, None], i8, NGRP), axis=1)

    elig = (gidx[None, :] == g0[:, None]) | (gidx[None, :] == g1[:, None])
    elig = elig | (gidx[None, :] == g2[:, None]) | (gidx[None, :] == g3[:, None])

    fl = flat[None, :]
    masked = jnp.where(elig, c, NEG)
    ids = jnp.zeros((rows, NGRP), dtype=jnp.int32)
    wts = jnp.zeros((rows, NGRP), dtype=jnp.float32)
    kv = jnp.arange(NGRP, dtype=jnp.int32)
    for k in range(TOPK):
        mv = jnp.max(masked, axis=1)                              # [R]
        hit = masked == mv[:, None]
        jk = jnp.min(jnp.where(hit, fl, NCOL), axis=1)            # [R]
        sk = jnp.sum(jnp.where(hit, s, 0.0), axis=1)              # [R]
        ids = ids + jnp.where(kv[None, :] == k, jk[:, None], 0)
        wts = wts + jnp.where(kv[None, :] == k, sk[:, None], 0.0)
        masked = jnp.where(hit, NEG, masked)

    tot = jnp.sum(wts, axis=1, keepdims=True) + 1e-20
    ids_ref[...] = ids
    w_ref[...] = (wts / tot) * 2.5


def _make(rows, nprog):
    body = functools.partial(_body, rows=rows)
    return pl.pallas_call(
        body,
        grid=(nprog,),
        in_specs=[
            pl.BlockSpec((rows, NCOL), lambda i: (i, 0)),
            pl.BlockSpec((NCOL,), lambda i: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((rows, TOPK), lambda i: (i, 0)),
            pl.BlockSpec((rows, TOPK), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((rows * nprog, TOPK), jnp.int32),
            jax.ShapeDtypeStruct((rows * nprog, TOPK), jnp.float32),
        ],
        name="router_topk",
        **({"interpret": pltpu.InterpretParams()} if jax.default_backend() != "tpu" else {}),
    )


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    rows, nprog = _pick_rows(tokens)
    padded = rows * nprog
    if padded != tokens:
        logits = jnp.pad(logits, ((0, padded - tokens), (0, 0)))
    ids, wts = _make(rows, nprog)(logits, e_score_correction_bias)
    if padded != tokens:
        ids = ids[:tokens]
        wts = wts[:tokens]
    return ids.astype(jnp.int32), wts.astype(jnp.float32)
