"""DeepSeek-V3 sigmoid grouped top-k router as one fused Pallas TPU kernel.

Each 128-token chunk is transposed in VMEM to [256 experts, 128 tokens] so that every
reduction over experts is an elementwise max/min across vregs (tokens live on lanes).
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

E = 256
G = 8
GS = 32
TOPG = 4
K = 8
SCALE = 2.5


def _route_chunk(x, bias_col):
    """x: [tokens_chunk, 256] f32 logits; bias_col: [256, 1]. Returns ids [8, C] i32, w [8, C] f32."""
    xt = x.T                                       # [256, C]
    c = xt.shape[1]
    scores = 1.0 / (1.0 + jnp.exp(-xt))
    choice = scores + bias_col                     # [256, C]

    # group scores: sum of top-2 inside each group of 32 experts
    grp = choice.reshape(G, GS, c)
    m1 = jnp.max(grp, axis=1, keepdims=True)       # [8,1,C]
    eq = grp == m1
    cnt = jnp.sum(eq.astype(jnp.int32), axis=1)    # [8,C]
    m2 = jnp.max(jnp.where(eq, -jnp.inf, grp), axis=1)
    m1s = m1[:, 0, :]
    m2 = jnp.where(cnt >= 2, m1s, m2)
    gs = m1s + m2                                  # [8, C]

    # rank of each group (stable: lower index wins exact ties)
    gidx = jax.lax.broadcasted_iota(jnp.int32, (G, c), 0)
    rank = jnp.zeros((G, c), jnp.int32)
    for h in range(G):
        o = gs[h:h + 1, :]
        beats = (o > gs) | ((o == gs) & (h < gidx))
        rank = rank + beats.astype(jnp.int32)
    keep = rank < TOPG                             # [8, C]

    masked = jnp.where(keep[:, None, :], grp, -jnp.inf).reshape(E, c)

    row = jax.lax.broadcasted_iota(jnp.int32, (E, c), 0)
    ids = []
    ws = []
    for _ in range(K):
        m = jnp.max(masked, axis=0, keepdims=True)
        idx = jnp.min(jnp.where(masked == m, row, E), axis=0, keepdims=True)
        sel = row == idx
        w = jnp.max(jnp.where(sel, scores, -jnp.inf), axis=0, keepdims=True)
        masked = jnp.where(sel, -jnp.inf, masked)
        ids.append(idx)
        ws.append(w)
    ids = jnp.concatenate(ids, axis=0)             # [8, C]
    w = jnp.concatenate(ws, axis=0)
    tot = jnp.sum(w, axis=0, keepdims=True) + 1e-20
    w = (w / tot) * SCALE
    return ids, w


def _kernel(x_ref, b_ref, ids_ref, w_ref, *, chunk, nchunks):
    bias_col = b_ref[...]                          # [256, 1]

    def body(i, carry):
        start = pl.multiple_of(i * chunk, chunk)
        x = x_ref[pl.ds(start, chunk), :]
        ids, w = _route_chunk(x, bias_col)
        ids_ref[pl.ds(start, chunk), :] = ids.T
        w_ref[pl.ds(start, chunk), :] = w.T
        return carry

    if nchunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, nchunks, body, 0)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    if tokens % 128 == 0:
        chunk, padded = 128, tokens
    elif tokens < 128 and tokens % 8 == 0:
        chunk, padded = tokens, tokens
    else:
        chunk = 128
        padded = -(-tokens // 128) * 128
    x = logits
    if padded != tokens:
        x = jnp.pad(logits, ((0, padded - tokens), (0, 0)))

    tb = min(padded, 1024)
    while padded % tb:
        tb //= 2
    nchunks = tb // chunk
    bias_col = e_score_correction_bias.reshape(E, 1).astype(jnp.float32)

    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else None
    ids, w = pl.pallas_call(
        functools.partial(_kernel, chunk=chunk, nchunks=nchunks),
        grid=(padded // tb,),
        in_specs=[
            pl.BlockSpec((tb, E), lambda i: (i, 0)),
            pl.BlockSpec((E, 1), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, K), lambda i: (i, 0)),
            pl.BlockSpec((tb, K), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((padded, K), jnp.int32),
            jax.ShapeDtypeStruct((padded, K), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
    )(x, bias_col)
    if padded != tokens:
        ids, w = ids[:tokens], w[:tokens]
    return ids, w
