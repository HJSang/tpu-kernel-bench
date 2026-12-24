"""Sliding-window (1024) causal GQA attention, Pallas TPU flash kernel.

Grid (batch, kv_head, q_block).  Each step holds one KV head's full K/V in VMEM
(re-fetched only when the head changes) and a BQ-row query block for the
query heads sharing that KV head, stacked along rows so the MXU sees
M = group * bq.  Only the kv blocks intersecting the window are visited; the
mask is applied only on the diagonal and window-edge blocks (static per
sub-block), the middle blocks run unmasked.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 168 ** -0.5
WINDOW = 1024
NEG = float(jnp.finfo(jnp.bfloat16).min)

BQ = 512   # query rows per grid step
SBQ = 256  # query rows per sub-block
BK = 256   # keys per kv block


def _classify(o, sbq, bk, window):
    """Static kv block offsets (relative to the grid block start, in bk units)."""
    lo = (o - (window - 1)) // bk
    hi = (o + sbq - 1) // bk
    diag, mid, edge = [], [], []
    for rb in range(lo, hi + 1):
        ks = rb * bk
        if ks + bk - 1 > o:
            diag.append(rb)
        elif ks < o + sbq - window:
            edge.append(rb)
        else:
            mid.append(rb)
    return diag, mid, edge


def _kernel(q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, group, hd, bq_grid,
            sbq, bk, window):
    qi = pl.program_id(2)
    kb0 = qi * (bq_grid // bk)
    rows = group * sbq

    for j in range(bq_grid // sbq):
        o = j * sbq
        qcat = jnp.concatenate(
            [q_ref[0, o:o + sbq, h * hd:(h + 1) * hd] for h in range(group)], axis=0)
        diag, mid, edge = _classify(o, sbq, bk, window)

        def block(kb, rb, first, masked):
            ks = pl.multiple_of(kb * bk, bk)
            k = k_ref[0, pl.ds(ks, bk), :]
            v = v_ref[0, pl.ds(ks, bk), :]
            s = jax.lax.dot_general(qcat, k, (((1,), (1,)), ((), ())),
                                    preferred_element_type=jnp.float32)
            s = s.astype(jnp.bfloat16).astype(jnp.float32) * SCALE
            s = s.astype(jnp.bfloat16).astype(jnp.float32)
            if masked:
                # diff = q_pos - k_pos = (r mod sbq) - c + (o - rb*bk)  (static)
                r = jax.lax.broadcasted_iota(jnp.int32, (rows, bk), 0)
                c = jax.lax.broadcasted_iota(jnp.int32, (rows, bk), 1)
                diff = (r & (sbq - 1)) - c + (o - rb * bk)
                allowed = (diff >= 0) & (diff < window)
                s = jnp.where(allowed, s, NEG)
            m_cur = jnp.max(s, axis=1, keepdims=True)
            if first:
                m_new = m_cur
            else:
                m_prev = m_sc[...]
                m_new = jnp.maximum(m_prev, m_cur)
            p = jnp.exp(s - m_new)
            psum = jnp.sum(p, axis=1, keepdims=True)
            pv = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
            if first:
                l_sc[...] = psum
                acc_sc[...] = pv
            else:
                alpha = jnp.exp(m_prev - m_new)
                l_sc[...] = alpha * l_sc[...] + psum
                acc_sc[...] = alpha * acc_sc[...] + pv
            m_sc[...] = m_new

        # Diagonal blocks first (lowest first): every row has an allowed key.
        for n, rb in enumerate(diag):
            block(kb0 + rb, rb, n == 0, True)

        if mid:
            r_lo, r_hi = mid[0], mid[-1] + 1
            start = jnp.maximum(kb0 + r_lo, 0)
            stop = jnp.maximum(kb0 + r_hi, 0)

            def body(kb, carry):
                block(kb, None, False, False)
                return carry

            jax.lax.fori_loop(start, stop, body, 0)

        for rb in edge:
            kb = kb0 + rb

            @pl.when(kb >= 0)
            def _():
                block(kb, rb, False, True)

        out = acc_sc[...] * (1.0 / l_sc[...])
        for h in range(group):
            o_ref[0, o:o + sbq, h * hd:(h + 1) * hd] = (
                out[h * sbq:(h + 1) * sbq].astype(o_ref.dtype))


def run(q, k, v):
    batch, tokens, q_heads, hd = q.shape
    kv_heads = k.shape[2]
    group = q_heads // kv_heads

    bq_grid = BQ if tokens >= BQ else max(SBQ, -(-tokens // SBQ) * SBQ)
    tpad = -(-tokens // bq_grid) * bq_grid
    if tpad != tokens:
        pad = ((0, 0), (0, tpad - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)

    q2 = q.reshape(batch, tpad, q_heads * hd)
    k2 = k.reshape(batch, tpad, kv_heads * hd)
    v2 = v.reshape(batch, tpad, kv_heads * hd)

    kernel = functools.partial(_kernel, group=group, hd=hd, bq_grid=bq_grid,
                               sbq=SBQ, bk=BK, window=WINDOW)
    rows = group * SBQ
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid=(batch, kv_heads, tpad // bq_grid),
        in_specs=[
            pl.BlockSpec((1, bq_grid, group * hd), lambda b, h, i: (b, i, h)),
            pl.BlockSpec((1, tpad, hd), lambda b, h, i: (b, 0, h)),
            pl.BlockSpec((1, tpad, hd), lambda b, h, i: (b, 0, h)),
        ],
        out_specs=pl.BlockSpec((1, bq_grid, group * hd), lambda b, h, i: (b, i, h)),
        out_shape=jax.ShapeDtypeStruct((batch, tpad, q_heads * hd), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, 1), jnp.float32),
            pltpu.VMEM((rows, hd), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(q2, k2, v2)
    out = out.reshape(batch, tpad, q_heads, hd)
    if tpad != tokens:
        out = out[:, :tokens]
    return out
