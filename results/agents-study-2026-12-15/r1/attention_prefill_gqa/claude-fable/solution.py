"""Causal GQA prefill attention: fused Pallas TPU kernel with causal block skipping.

One grid step = (batch, KV head, query block).  The G query heads of a KV group are stacked into one
[G*bq, 128] MXU operand, K/V of the KV head stay resident in VMEM, and only key chunks at or below the
causal diagonal are ever computed (about half of the T x T score matrix is skipped).

Two passes over the needed key chunks, all in VMEM:
  1. scores = bf16(bf16(q @ k.T) * scale) (masked on the diagonal chunk), stored as bf16; running row max.
  2. e = exp(f32(scores) - max); row sum; acc += bf16(e) @ v (f32 accumulation).
out = bf16(acc / sum).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
LANES = 128
TRANS_B = (((1,), (1,)), ((), ()))
BF16_MIN = float(jnp.finfo(jnp.bfloat16).min)


def _fold(x, op):
    """[R, n*128] -> [R, 128] by an elementwise op over the 128-lane slabs (no lane reduction)."""
    n = x.shape[1] // LANES
    slabs = [x[:, c * LANES:(c + 1) * LANES] for c in range(n)]
    while len(slabs) > 1:
        nxt = [op(slabs[a], slabs[a + 1]) for a in range(0, len(slabs) - 1, 2)]
        if len(slabs) % 2:
            nxt.append(slabs[-1])
        slabs = nxt
    return slabs[0]


def _kernel(q_ref, k_ref, v_ref, o_ref, qs_ref, s_ref, pm_ref, ps_ref, acc_ref, *, groups, bq, bk):
    d = LANES
    rows = groups * bq
    reps = bk // LANES
    i = pl.program_id(2)
    jd = (i * bq) // bk                 # key chunk that holds this query block's diagonal
    off = i * bq - jd * bk              # first query row's column inside that chunk

    # Stack the group's query heads: [G*bq, 128].
    for h in range(groups):
        qs_ref[h * bq:(h + 1) * bq, :] = q_ref[0, :, h * d:(h + 1) * d]

    def scores(j):
        start = pl.multiple_of(j * bk, bk)
        kj = k_ref[0, pl.ds(start, bk), :]
        s = lax.dot_general(qs_ref[...], kj, TRANS_B, preferred_element_type=jnp.float32)
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE   # bf16(q @ k.T) * scale
        return s.astype(jnp.bfloat16)                            # bf16 scaled scores

    # ---- pass 1: diagonal chunk (masked), then the full chunks below it.
    sd = scores(jd)
    row = lax.broadcasted_iota(jnp.int32, (rows, bk), 0)
    col = lax.broadcasted_iota(jnp.int32, (rows, bk), 1)
    allowed = col <= ((row & (bq - 1)) + off)
    sd = jnp.where(allowed, sd.astype(jnp.float32), BF16_MIN)
    s_ref[jd] = sd.astype(jnp.bfloat16)
    pm_ref[...] = _fold(sd, jnp.maximum)

    def pass1(j, carry):
        sb = scores(j)
        s_ref[j] = sb
        pm_ref[...] = jnp.maximum(pm_ref[...], _fold(sb.astype(jnp.float32), jnp.maximum))
        return carry

    lax.fori_loop(0, jd, pass1, 0)

    # Row max, broadcast over lanes: [rows, 128].
    pm_ref[...] = lax.broadcast_in_dim(jnp.max(pm_ref[...], axis=1), (rows, LANES), (0,))
    ps_ref[...] = jnp.zeros((rows, LANES), jnp.float32)
    acc_ref[...] = jnp.zeros((rows, d), jnp.float32)

    # ---- pass 2: exp, row sums and P @ V over the same chunks.
    def pass2(j, carry):
        m = pm_ref[...]
        if reps > 1:
            m = jnp.tile(m, (1, reps))
        e = jnp.exp(s_ref[j].astype(jnp.float32) - m)
        ps_ref[...] += _fold(e, jnp.add)
        start = pl.multiple_of(j * bk, bk)
        vj = v_ref[0, pl.ds(start, bk), :]
        acc_ref[...] += lax.dot_general(e.astype(jnp.bfloat16), vj, (((1,), (0,)), ((), ())),
                                        preferred_element_type=jnp.float32)
        return carry

    lax.fori_loop(0, jd + 1, pass2, 0)

    l = lax.broadcast_in_dim(jnp.sum(ps_ref[...], axis=1), (rows, LANES), (0,))
    out = (acc_ref[...] / l).astype(jnp.bfloat16)
    for h in range(groups):
        o_ref[0, :, h * d:(h + 1) * d] = out[h * bq:(h + 1) * bq, :]


def _attention(q, k, v, bq, bk):
    batch, tokens, q_heads, d = q.shape
    kv_heads = k.shape[2]
    groups = q_heads // kv_heads
    tp = -(-tokens // bk) * bk
    if tp != tokens:  # zero keys/queries past the end: causally invisible to real queries, sliced off below
        pad = ((0, 0), (0, tp - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    q3 = q.reshape(batch, tp, q_heads * d)
    k3 = k.reshape(batch, tp, kv_heads * d)
    v3 = v.reshape(batch, tp, kv_heads * d)
    rows = groups * bq
    nk = tp // bk

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, groups=groups, bq=bq, bk=bk),
        grid=(batch, kv_heads, tp // bq),
        in_specs=[
            pl.BlockSpec((1, bq, groups * d), lambda b, g, i: (b, i, g)),
            pl.BlockSpec((1, tp, d), lambda b, g, i: (b, 0, g)),
            pl.BlockSpec((1, tp, d), lambda b, g, i: (b, 0, g)),
        ],
        out_specs=pl.BlockSpec((1, bq, groups * d), lambda b, g, i: (b, i, g)),
        out_shape=jax.ShapeDtypeStruct((batch, tp, q_heads * d), jnp.bfloat16),
        scratch_shapes=[
            pltpu.VMEM((rows, d), jnp.bfloat16),          # stacked query heads
            pltpu.VMEM((nk, rows, bk), jnp.bfloat16),     # bf16 scaled scores of this query block
            pltpu.VMEM((rows, LANES), jnp.float32),       # running / final row max
            pltpu.VMEM((rows, LANES), jnp.float32),       # lane-partial row sums
            pltpu.VMEM((rows, d), jnp.float32),           # P @ V accumulator
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary", "arbitrary"),
            vmem_limit_bytes=56 * 1024 * 1024,
        ),
        **kwargs,
    )(q3, k3, v3)
    out = out.reshape(batch, tp, q_heads, d)
    if tp != tokens:
        out = out[:, :tokens]
    return out


def _xla(q, k, v):
    """Plain-JAX path for shapes the kernel does not cover."""
    qt = jnp.transpose(q, (2, 0, 1, 3))
    kt = jnp.transpose(k, (2, 0, 1, 3))
    vt = jnp.transpose(v, (2, 0, 1, 3))
    groups = q.shape[2] // k.shape[2]
    tokens = q.shape[1]
    allowed = jnp.arange(tokens)[:, None] >= jnp.arange(tokens)[None, :]

    def one_head(h):
        kh, vh = kt[h // groups], vt[h // groups]
        scores = jnp.einsum("btd,bsd->bts", qt[h], kh, preferred_element_type=jnp.float32)
        scores = scores.astype(jnp.bfloat16) * SCALE
        scores = jnp.where(allowed, scores, jnp.finfo(jnp.bfloat16).min)
        p = jax.nn.softmax(scores.astype(jnp.float32), axis=-1).astype(jnp.bfloat16)
        return jnp.einsum("bts,bsd->btd", p, vh, preferred_element_type=jnp.float32).astype(jnp.bfloat16)

    out = lax.map(one_head, jnp.arange(q.shape[2]))
    return jnp.transpose(out, (1, 2, 0, 3))


def _block_sizes(tokens, groups):
    """(bq, bk) from shapes alone, or None for the plain-JAX path."""
    if tokens <= 2048:
        bq, bk = (256, 256) if tokens > 128 else (128, 128)
    else:
        bq, bk = 128, 512
    tp = -(-tokens // bk) * bk
    score_bytes = groups * bq * tp * 2            # bf16 score scratch held in VMEM
    if score_bytes > 8 * 1024 * 1024 and bq > 128:
        bq = 128
        score_bytes = groups * bq * tp * 2
    kv_bytes = 4 * tp * LANES * 2                 # K and V blocks, double-buffered
    if score_bytes + kv_bytes > 20 * 1024 * 1024:
        return None
    return bq, bk


def run(q, k, v):
    _, tokens, q_heads, d = q.shape
    kv_heads = k.shape[2]
    sizes = None
    if d == LANES and q_heads % kv_heads == 0:
        sizes = _block_sizes(tokens, q_heads // kv_heads)
    if sizes is None:
        return _xla(q, k, v)
    return _attention(q, k, v, *sizes)
