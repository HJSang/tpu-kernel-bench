"""Sliding-window GQA attention (Gemma 3 prefill) as a banded Pallas TPU kernel.

Only the 1024-key band is computed: each 128-row query tile scores against a
(1024 + 128)-key window that is sliced out of a VMEM-resident K/V column block
of the tile's KV head. No transposes: q/out are viewed as [T, q_heads*128] and
k/v as [T, kv_heads*128], so one head is a lane-aligned 128-column slice.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
TILE = 128  # query rows per in-kernel tile (and window start alignment)


def _span(q_ref, k_ref, v_ref, o_ref, u_lo, u_hi, win, *, rows, tile, rep, dim, clamp):
    """Query tiles u_lo..u_hi-1 of this grid step, each against a `win`-key window ending at its
    last row. A real loop: one body's temporaries live in VMEM at a time."""
    n = pl.program_id(1)
    neg = float(jnp.finfo(jnp.bfloat16).min)

    def cap_for(delta):
        # key j = s0 + c, query i = i0 + r, delta = i0 - s0: allowed iff i - 1023 <= j <= i.
        # Returned as a float32 sign (+ allowed, - masked) so it can be hoisted out of the loop.
        r = lax.broadcasted_iota(jnp.int32, (tile, win), 0)
        c = lax.broadcasted_iota(jnp.int32, (tile, win), 1)
        d = c - r
        return jnp.where((d <= delta) & (d > delta - WINDOW), 1.0, -1.0).astype(jnp.float32)

    static_cap = None if clamp else cap_for(win - tile)

    def body(u, carry):
        row0 = pl.multiple_of(u * tile, tile)
        i0 = n * rows + row0  # first query position of this tile
        if clamp:
            s0 = pl.multiple_of(jnp.maximum(i0 + tile - win, 0), tile)  # first key of the window
            cap = cap_for(i0 - s0)
        else:
            s0 = pl.multiple_of(i0 + tile - win, tile)
            cap = static_cap
        kw = k_ref[pl.ds(s0, win), :]
        vw = v_ref[pl.ds(s0, win), :]
        for j in range(rep):
            qb = q_ref[pl.ds(row0, tile), j * dim:(j + 1) * dim]
            s = lax.dot_general(qb, kw, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32)
            s = s.astype(jnp.bfloat16).astype(jnp.float32) * jnp.float32(SCALE)
            s = s.astype(jnp.bfloat16).astype(jnp.float32)
            s = jnp.where(cap > 0, s, neg)
            m = jnp.max(s, axis=1)[:, None]
            e = jnp.exp(s - m)
            l = jnp.sum(e, axis=1)[:, None]
            p = (e * (1.0 / l)).astype(jnp.bfloat16)
            o = lax.dot_general(p, vw, (((1,), (0,)), ((), ())),
                                preferred_element_type=jnp.float32)
            o_ref[pl.ds(row0, tile), j * dim:(j + 1) * dim] = o.astype(o_ref.dtype)
        return carry

    lax.fori_loop(u_lo, u_hi, body, ())


def _kernel(q_ref, k_ref, v_ref, o_ref, *, rows, tile, rep, dim, win):
    n = pl.program_id(1)
    tiles = rows // tile
    span = functools.partial(_span, q_ref, k_ref, v_ref, o_ref, rows=rows, tile=tile, rep=rep, dim=dim)

    @pl.when(n == 0)
    def _():
        # Sequence start (rows <= WINDOW): causal attention over keys [0, u_hi*tile) only.
        step = 2 if tiles % 2 == 0 else 1
        for u_lo in range(0, tiles, step):
            span(u_lo, u_lo + step, (u_lo + step) * tile, clamp=True)

    @pl.when(n > 0)
    def _():
        # With rows >= WINDOW the window start i0 - WINDOW is never negative and the mask is static.
        span(0, tiles, win, clamp=rows < WINDOW)


def _attend(q2, k2, v2, *, groups, rep, dim, rows, tile):
    """q2 [Tp, groups*rep*dim], k2/v2 [Tp, groups*dim] -> out [Tp, groups*rep*dim]."""
    tp = q2.shape[0]
    win = WINDOW + tile
    kernel = functools.partial(_kernel, rows=rows, tile=tile, rep=rep, dim=dim, win=win)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid=(groups, tp // rows),
        in_specs=[
            pl.BlockSpec((rows, rep * dim), lambda g, n: (n, g)),
            pl.BlockSpec((tp, dim), lambda g, n: (0, g)),
            pl.BlockSpec((tp, dim), lambda g, n: (0, g)),
        ],
        out_specs=pl.BlockSpec((rows, rep * dim), lambda g, n: (n, g)),
        out_shape=jax.ShapeDtypeStruct(q2.shape, q2.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(q2, k2, v2)


def _baseline(q, k, v):
    def head_attention(q, k, v):
        scores = jnp.dot(q, k.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        scores = (scores * SCALE).astype(jnp.bfloat16)
        positions = jnp.arange(q.shape[0])
        allowed = ((positions[None, :] <= positions[:, None])
                   & (positions[None, :] > positions[:, None] - WINDOW))
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        probs = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.dot(probs, v, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    batch, tokens, q_heads, head_dim = q.shape
    repeats = q_heads // k.shape[2]
    k = jnp.repeat(k, repeats, axis=2)
    v = jnp.repeat(v, repeats, axis=2)
    q = q.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    k = k.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    v = v.transpose(0, 2, 1, 3).reshape(batch * q_heads, tokens, head_dim)
    out = jax.lax.map(lambda qkv: head_attention(*qkv), (q, k, v))
    return out.reshape(batch, q_heads, tokens, head_dim).transpose(0, 2, 1, 3)


def run(q, k, v):
    batch, tokens, q_heads, dim = q.shape
    kv_heads = k.shape[2]
    rep = q_heads // kv_heads
    if dim % 128 != 0 or q_heads != rep * kv_heads or q.dtype != jnp.bfloat16:
        return _baseline(q, k, v)
    tile = TILE
    rows = 1024 if tokens % 1024 == 0 else tile  # query rows per grid step
    tp = max(-(-tokens // rows) * rows, WINDOW + tile)
    tp = -(-tp // rows) * rows
    outs = []
    for b in range(batch):
        q2 = q[b].reshape(tokens, q_heads * dim)
        k2 = k[b].reshape(tokens, kv_heads * dim)
        v2 = v[b].reshape(tokens, kv_heads * dim)
        if tp != tokens:
            pad = ((0, tp - tokens), (0, 0))
            q2, k2, v2 = jnp.pad(q2, pad), jnp.pad(k2, pad), jnp.pad(v2, pad)
        o2 = _attend(q2, k2, v2, groups=kv_heads, rep=rep, dim=dim, rows=rows, tile=tile)
        outs.append(o2[:tokens].reshape(tokens, q_heads, dim))
    return outs[0][None] if batch == 1 else jnp.stack(outs)
