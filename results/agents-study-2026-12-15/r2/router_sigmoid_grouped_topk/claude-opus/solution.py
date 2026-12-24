"""DeepSeek-V3 sigmoid grouped top-k router as a Pallas TPU kernel.

Layout trick: each 128-token chunk is transposed in VMEM to [256 experts, 128 tokens]
so every reduction over experts is an elementwise reduction across vregs (VALU) plus a
single 8-sublane reduce, and tokens fill the lanes.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NEG = -jnp.inf


def _route_chunk(xt, bias_col):
    """xt: [256, C] float32 logits (experts on sublanes). Returns ids [8,C] i32, w [8,C] f32."""
    c = xt.shape[1]
    s = 1.0 / (1.0 + jnp.exp(-xt))
    ch = s + bias_col
    # group scores: sum of top-2 per group of 32
    blks = [ch[32 * g:32 * (g + 1)] for g in range(8)]
    gs = []
    for g in range(8):
        b = blks[g]
        m1 = jnp.max(b, axis=0, keepdims=True)
        eq = b == m1
        cnt = jnp.sum(eq.astype(jnp.float32), axis=0, keepdims=True)
        m2 = jnp.max(jnp.where(eq, NEG, b), axis=0, keepdims=True)
        m2 = jnp.where(cnt >= 2.0, m1, m2)
        gs.append(m1 + m2)
    # keep the 4 best groups (stable lower index on exact ties)
    masked = []
    for g in range(8):
        rank = jnp.zeros((1, c), jnp.float32)
        for h in range(8):
            if h == g:
                continue
            beat = (gs[h] >= gs[g]) if h < g else (gs[h] > gs[g])
            rank = rank + beat.astype(jnp.float32)
        keep = rank < 4.0
        masked.append(jnp.where(keep, blks[g], NEG))
    row = [jax.lax.broadcasted_iota(jnp.int32, (32, c), 0) + 32 * g for g in range(8)]

    def colmax(parts):
        acc = parts[0]
        for p in parts[1:]:
            acc = jnp.maximum(acc, p)
        return jnp.max(acc, axis=0, keepdims=True)

    def colmin(parts):
        acc = parts[0]
        for p in parts[1:]:
            acc = jnp.minimum(acc, p)
        return jnp.min(acc, axis=0, keepdims=True)

    sblk = [s[32 * g:32 * (g + 1)] for g in range(8)]
    ids_rows, w_rows = [], []
    prev = None
    for k in range(8):
        cand = masked if prev is None else [jnp.where(p < prev, p, NEG) for p in masked]
        mk = colmax(cand)
        eqs = [p == mk for p in cand]
        idx = colmin([jnp.where(e, r, 256) for e, r in zip(eqs, row)])
        w = colmax([jnp.where(e, sb, 0.0) for e, sb in zip(eqs, sblk)])
        ids_rows.append(idx)
        w_rows.append(w)
        prev = mk
    tot = ((w_rows[0] + w_rows[1]) + (w_rows[2] + w_rows[3])) + ((w_rows[4] + w_rows[5]) + (w_rows[6] + w_rows[7]))
    r8 = jax.lax.broadcasted_iota(jnp.int32, (8, c), 0)
    ids8 = jnp.zeros((8, c), jnp.float32)
    w8 = jnp.zeros((8, c), jnp.float32)
    for k in range(8):
        ids8 = jnp.where(r8 == k, ids_rows[k].astype(jnp.float32), ids8)
        w8 = jnp.where(r8 == k, (w_rows[k] / (tot + 1e-20)) * 2.5, w8)
    return ids8, w8


def _to_cols(a8):
    """[8, 128] -> [128, 8] via an aligned 128x128 f32 transpose."""
    c = a8.shape[1]
    t = jnp.concatenate([a8, jnp.zeros((c - 8, c), jnp.float32)], axis=0).T
    return t[:, :8]


def _kernel(x_ref, b_ref, ids_ref, w_ref, *, chunk, nchunks):
    bias_col = b_ref[...]  # [256, 1]

    def body(i, carry):
        start = pl.multiple_of(i * chunk, chunk)
        xb = x_ref[pl.ds(start, chunk), :]
        if chunk < 128:
            xb = jnp.concatenate([xb, jnp.zeros((128 - chunk, 256), jnp.float32)], axis=0)
        ids, w = _route_chunk(xb.T, bias_col)
        ids_ref[pl.ds(start, chunk), :] = _to_cols(ids)[:chunk].astype(jnp.int32)
        w_ref[pl.ds(start, chunk), :] = _to_cols(w)[:chunk]
        return carry

    if nchunks == 1:
        body(0, 0)
    else:
        jax.lax.fori_loop(0, nchunks, body, 0)


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    x = logits
    if tokens % 128 == 0:
        tp, chunk = tokens, 128
    elif tokens < 128 and tokens % 8 == 0:
        tp, chunk = tokens, tokens
    else:
        tp = ((tokens + 127) // 128) * 128
        chunk = 128
        x = jnp.pad(logits, ((0, tp - tokens), (0, 0)))
    tb = min(tp, 1024)
    while tp % tb:
        tb -= chunk
    bias_col = e_score_correction_bias.reshape(256, 1)
    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    ids, w = pl.pallas_call(
        functools.partial(_kernel, chunk=chunk, nchunks=tb // chunk),
        grid=(tp // tb,),
        in_specs=[
            pl.BlockSpec((tb, 256), lambda i: (i, 0)),
            pl.BlockSpec((256, 1), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((tb, 8), lambda i: (i, 0)),
            pl.BlockSpec((tb, 8), lambda i: (i, 0)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((tp, 8), jnp.int32),
            jax.ShapeDtypeStruct((tp, 8), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        **kwargs,
    )(x, bias_col)
    if tp != tokens:
        ids, w = ids[:tokens], w[:tokens]
    return ids, w
