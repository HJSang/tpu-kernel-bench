"""Pallas TPU DeepSeek-V3 sigmoid grouped top-k router.

Each grid step takes a block of tokens, transposes 128-token chunks so experts
sit on sublanes and tokens on lanes; every reduction over experts is then a
cheap elementwise max across vregs.  Top-k is done by 8 rounds of
argmax (lowest index on exact ties) + knock-out.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_E = 256
_G = 8
_GS = 32
_K = 8
_LANES = 128


def _kernel(x_ref, b_ref, ids_ref, w_ref, *, n_chunks):
    b = b_ref[...]  # (256, 1)
    neg_inf = jnp.float32(-jnp.inf)

    def chunk(j, carry):
        start = pl.multiple_of(j * _LANES, _LANES)
        x = x_ref[pl.ds(start, _LANES), :]  # (128, 256)
        xt = x.T  # (256, 128): experts on sublanes, tokens on lanes
        s = 1.0 / (1.0 + jnp.exp(-xt))
        c = s + b
        c3 = c.reshape(_G, _GS, _LANES)
        m1 = jnp.max(c3, axis=1, keepdims=True)  # (8,1,128)
        is_max = c3 == m1
        cnt = jnp.sum(is_max.astype(jnp.int32), axis=1)  # (8,128)
        m2 = jnp.max(jnp.where(is_max, neg_inf, c3), axis=1)  # (8,128)
        m1 = m1[:, 0, :]
        g = m1 + jnp.where(cnt >= 2, m1, m2)  # (8,128) group scores

        gi = jax.lax.broadcasted_iota(jnp.int32, (_G, _LANES), 0)
        rank = jnp.zeros((_G, _LANES), jnp.int32)
        for k in range(_G):
            gk = g[k:k + 1, :]
            beats = (gk > g) | ((gk == g) & (gi > k))
            rank = rank + beats.astype(jnp.int32)
        keep = rank < 4  # (8,128)

        masked = jnp.where(keep[:, None, :], c3, neg_inf).reshape(_E, _LANES)
        iota = jax.lax.broadcasted_iota(jnp.int32, (_E, _LANES), 0)
        ids = []
        ws = []
        for _ in range(_K):
            m = jnp.max(masked, axis=0, keepdims=True)
            idx = jnp.min(jnp.where(masked == m, iota, _E), axis=0, keepdims=True)
            sel = iota == idx
            ws.append(jnp.max(jnp.where(sel, s, 0.0), axis=0, keepdims=True))
            ids.append(idx)
            masked = jnp.where(sel, neg_inf, masked)
        ids = jnp.concatenate(ids, axis=0)  # (8,128)
        w = jnp.concatenate(ws, axis=0)  # (8,128)
        tot = jnp.sum(w, axis=0, keepdims=True)
        w = (w / (tot + jnp.float32(1e-20))) * jnp.float32(2.5)
        ids_ref[pl.ds(start, _LANES), :] = ids.T
        w_ref[pl.ds(start, _LANES), :] = w.T
        return carry

    jax.lax.fori_loop(0, n_chunks, chunk, 0)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    padded = -(-tokens // _LANES) * _LANES
    tb = min(512, padded)
    grid = -(-tokens // tb)
    bias = e_score_correction_bias.astype(jnp.float32).reshape(_E, 1)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, w = pl.pallas_call(
        functools.partial(_kernel, n_chunks=tb // _LANES),
        grid=(grid,),
        in_specs=[
            pl.BlockSpec((tb, _E), lambda i: (i, 0)),
            pl.BlockSpec((_E, 1), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, _K), lambda i: (i, 0)),
            pl.BlockSpec((tb, _K), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tokens, _K), jnp.int32),
            jax.ShapeDtypeStruct((tokens, _K), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kwargs,
    )(logits.astype(jnp.float32), bias)
    return ids, w
