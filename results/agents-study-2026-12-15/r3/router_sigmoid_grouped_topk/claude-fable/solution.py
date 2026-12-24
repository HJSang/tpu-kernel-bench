"""DeepSeek-V3 sigmoid grouped top-k router as one Pallas TPU kernel.

Layout: logits are transposed to [256 experts, tokens] so tokens lie along lanes and every reduction
over experts is elementwise between (8, W) row blocks plus one 8-sublane reduction. The kernel does
sigmoid + bias, exact per-group top-2 (with multiplicity), the top-4 group mask, and eight
max/threshold passes that also pick up the expert id and unbiased score of each maximum.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_E = 256          # experts
_G = 8            # groups
_RB = _E // 8     # row blocks of 8 experts
_K = 8            # experts kept
_NEG = float("-inf")


def _kernel(x_ref, b_ref, sub_ref, ids_ref, w_ref, c_ref, s_ref):
    w = x_ref.shape[1]
    shape = (8, w)
    sub = sub_ref[...]  # (8, w) float32, value = sublane index 0..7

    def red_max(v):
        return jnp.max(v, axis=0, keepdims=True)

    def bcast(v):
        return jnp.broadcast_to(v, shape)

    # Phase 1: scores, biased choice, and the sum of each group's top two (duplicates counted).
    group_scores = []
    for g in range(_G):
        t = []
        for q in range(4):
            j = 4 * g + q
            x = x_ref[8 * j:8 * j + 8, :]
            s = 1.0 / (1.0 + jnp.exp(-x))
            c = s + b_ref[8 * j:8 * j + 8, :]
            s_ref[8 * j:8 * j + 8, :] = s
            c_ref[8 * j:8 * j + 8, :] = c
            t.append(c)
        h0, l0 = jnp.maximum(t[0], t[1]), jnp.minimum(t[0], t[1])
        h1, l1 = jnp.maximum(t[2], t[3]), jnp.minimum(t[2], t[3])
        a1 = jnp.maximum(h0, h1)                                    # per-sublane largest
        a2 = jnp.maximum(jnp.minimum(h0, h1), jnp.maximum(l0, l1))  # per-sublane second
        m1 = red_max(a1)
        eq = a1 == bcast(m1)
        cnt = jnp.sum(jnp.where(eq, 1.0, 0.0), axis=0, keepdims=True)
        m2 = red_max(jnp.where(eq, a2, a1))
        m2 = jnp.where(cnt > 1.5, m1, m2)
        group_scores.append(m1 + m2)                                # (1, w)

    # Phase 2: keep the four best groups (rank = number of strictly larger group scores).
    pens = []
    for g in range(_G):
        rank = None
        for j in range(_G):
            if j == g:
                continue
            one = jnp.where(group_scores[j] > group_scores[g], 1.0, 0.0)
            rank = one if rank is None else rank + one
        pens.append(bcast(jnp.where(rank < 3.5, 0.0, _NEG)))

    # Pass 0: mask ineligible groups to -inf, first maximum.
    acc = None
    for j in range(_RB):
        cm = c_ref[8 * j:8 * j + 8, :] + pens[j // 4]
        c_ref[8 * j:8 * j + 8, :] = cm
        acc = cm if acc is None else jnp.maximum(acc, cm)
    m_b = bcast(red_max(acc))

    # Passes 1..8: locate maximum k (expert id, unbiased score) and find the next smaller maximum.
    ids, scs = [], []
    for k in range(_K):
        last = k == _K - 1
        jf = jnp.full(shape, -1.0, jnp.float32)
        sc = jnp.full(shape, -1.0, jnp.float32)
        acc = jnp.full(shape, _NEG, jnp.float32)
        for j in range(_RB):
            v = c_ref[8 * j:8 * j + 8, :]
            eq = v == m_b
            jf = jnp.where(eq, float(j), jf)
            sc = jnp.where(eq, s_ref[8 * j:8 * j + 8, :], sc)
            if not last:
                acc = jnp.maximum(acc, jnp.where(v < m_b, v, _NEG))
        ids.append(jnp.maximum(red_max(jf * 8.0 + sub), 0.0))  # (1, w)
        scs.append(jnp.maximum(red_max(sc), 0.0))               # (1, w)
        if not last:
            m_b = bcast(red_max(acc))

    total = scs[0]
    for k in range(1, _K):
        total = total + scs[k]
    den = total + 1e-20

    out_i = bcast(ids[_K - 1])
    out_w = bcast((scs[_K - 1] / den) * 2.5)
    for k in range(_K - 2, -1, -1):
        sel = sub == float(k)
        out_i = jnp.where(sel, bcast(ids[k]), out_i)
        out_w = jnp.where(sel, bcast((scs[k] / den) * 2.5), out_w)
    ids_ref[...] = out_i.astype(jnp.int32)
    w_ref[...] = out_w


def run(logits, e_score_correction_bias):
    tokens = logits.shape[0]
    logits = logits.astype(jnp.float32)
    bias = e_score_correction_bias.astype(jnp.float32)

    if tokens <= 512:
        wb, tp = tokens, tokens          # one block equal to the whole array
    else:
        wb = 512
        tp = -(-tokens // wb) * wb
    steps = tp // wb

    xt = logits.T                                             # [256, tokens]
    if tp != tokens:
        xt = jnp.pad(xt, ((0, 0), (0, tp - tokens)))
    bias_b = jnp.broadcast_to(bias[:, None], (_E, wb))
    sub = jnp.broadcast_to(jnp.arange(8, dtype=jnp.float32)[:, None], (8, wb))

    interpret = False if jax.default_backend() == "tpu" else pltpu.InterpretParams()
    ids_t, w_t = pl.pallas_call(
        _kernel,
        grid=(steps,),
        in_specs=[
            pl.BlockSpec((_E, wb), lambda i: (0, i)),
            pl.BlockSpec((_E, wb), lambda i: (0, 0)),
            pl.BlockSpec((8, wb), lambda i: (0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((_K, wb), lambda i: (0, i)),
            pl.BlockSpec((_K, wb), lambda i: (0, i)),
        ],
        out_shape=[
            jax.ShapeDtypeStruct((_K, tp), jnp.int32),
            jax.ShapeDtypeStruct((_K, tp), jnp.float32),
        ],
        scratch_shapes=[
            pltpu.VMEM((_E, wb), jnp.float32),
            pltpu.VMEM((_E, wb), jnp.float32),
        ],
        interpret=interpret,
    )(xt, bias_b, sub)

    if tp != tokens:
        ids_t = ids_t[:, :tokens]
        w_t = w_t[:, :tokens]
    return ids_t.T, w_t.T
