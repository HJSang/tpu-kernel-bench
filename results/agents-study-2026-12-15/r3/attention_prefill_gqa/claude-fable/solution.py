"""Causal GQA prefill attention: fused flash-style Pallas TPU kernel.

One grid step = one KV head x a sub-group of its query heads x one query block. The query heads of a
group are stacked into one [rows, 128] MXU operand, K/V of the KV head stay resident in VMEM, and an
in-kernel loop walks only the key blocks at or below the causal diagonal (online softmax), so the
masked upper triangle is never computed and no score matrix ever touches HBM.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

SCALE = 128.0 ** -0.5
BF16_MIN = float(jnp.finfo(jnp.bfloat16).min)
F32_MIN = float(jnp.finfo(jnp.float32).min)


def _xla_run(q, k, v):
    """Plain XLA path (the baseline's), for shapes the kernel does not tile."""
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


def _kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref, *, blk, rows, wf):
    assert wf in (2, 4)
    qi = pl.program_id(1)
    reps = blk // 128
    trans_b = (((1,), (1,)), ((), ()))

    def scores(j):
        # [rows, blk] f32 holding bf16 values: bf16(bf16(q @ k.T) * scale)
        s = lax.dot_general(q_ref[0], k_ref[0, j], trans_b, preferred_element_type=jnp.float32)
        # scale the bf16 scores in f32 (exact scale, as the reference does), then round to bf16 again
        s = s.astype(jnp.bfloat16).astype(jnp.float32) * jnp.float32(SCALE)
        return s.astype(jnp.bfloat16).astype(jnp.float32)

    def event(js, diagonal):
        """One online-softmax update over the key blocks `js` (one row-statistics pass for all of them)."""
        ss = [scores(j) for j in js]
        if diagonal:
            row = lax.broadcasted_iota(jnp.int32, (rows, blk), 0) & (blk - 1)  # token within the block
            col = lax.broadcasted_iota(jnp.int32, (rows, blk), 1)
            ss[-1] = jnp.where(col <= row, ss[-1], BF16_MIN)
        m_prev = m_ref[...]  # [rows, 128], every lane the same
        m_curr = jnp.max(functools.reduce(jnp.maximum, ss), axis=1)[:, None]
        m_next = jnp.maximum(m_prev, m_curr)
        m_wide = jnp.tile(m_next, (1, reps))
        alpha = jnp.exp(m_prev - m_next)
        ps = [jnp.exp(s - m_wide) for s in ss]
        l_next = alpha * l_ref[...] + jnp.sum(functools.reduce(jnp.add, ps), axis=1)[:, None]
        acc = alpha * acc_ref[...]
        for j, p in zip(js, ps):
            acc = acc + lax.dot_general(p.astype(jnp.bfloat16), v_ref[0, j], (((1,), (0,)), ((), ())),
                                        preferred_element_type=jnp.float32)
        return m_next, l_next, acc

    def stored_event(js):
        m, l, acc = event(js, False)
        m_ref[...] = m
        l_ref[...] = l
        acc_ref[...] = acc

    m_ref[...] = jnp.full(m_ref.shape, F32_MIN, jnp.float32)
    l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)
    acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    # Key blocks strictly below the diagonal, wf at a time.
    n_wide = lax.div(qi, wf)

    def wide_body(i, carry):
        stored_event([i * wf + t for t in range(wf)])
        return carry

    lax.fori_loop(0, n_wide, wide_body, None)

    # The remaining qi % wf full blocks and the masked diagonal block: a pair of full blocks if at least
    # two remain (wf == 4), then the diagonal block together with the last odd full block, if any.
    rem = qi - n_wide * wf
    if wf == 4:

        @pl.when(rem >= 2)
        def _():
            stored_event([n_wide * wf, n_wide * wf + 1])

        odd = rem - 2 * lax.div(rem, 2)
    else:
        odd = rem

    @pl.when(odd == 1)
    def _():
        _, l, acc = event([qi - 1, qi], True)
        o_ref[0] = (acc / l).astype(o_ref.dtype)

    @pl.when(odd == 0)
    def _():
        _, l, acc = event([qi], True)
        o_ref[0] = (acc / l).astype(o_ref.dtype)


def _plan(batch, tokens, q_heads, kv_heads):
    """(block, heads per step) or None for the XLA path. Static: shapes only."""
    if kv_heads == 0 or q_heads % kv_heads or tokens < 512:
        return None
    blk = 256
    if tokens % blk:
        return None
    groups = q_heads // kv_heads
    target = 1024 // blk  # about 1024 stacked query rows per step
    gs = 1
    for cand in range(1, groups + 1):
        if groups % cand == 0 and cand <= target:
            gs = cand
    wf = 4
    return blk, gs, wf


def _flash(q, k, v, blk, gs, wf, interpret):
    batch, tokens, q_heads, d = q.shape
    kv_heads = k.shape[2]
    groups = q_heads // kv_heads
    ngs = groups // gs
    nq = tokens // blk
    rows = gs * blk
    n = batch * kv_heads * ngs

    # q[b, t, h, d] -> [b, kv, sub, qblock, head-in-sub, t-in-block, d] -> [n, nq * rows, d]
    qs = q.reshape(batch, nq, blk, kv_heads, ngs, gs, d)
    qs = jnp.transpose(qs, (0, 3, 4, 1, 5, 2, 6)).reshape(n, nq * rows, d)
    ks = jnp.transpose(k, (0, 2, 1, 3)).reshape(batch * kv_heads, nq, blk, d)
    vs = jnp.transpose(v, (0, 2, 1, 3)).reshape(batch * kv_heads, nq, blk, d)

    kwargs = {}
    if interpret:
        kwargs["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        functools.partial(_kernel, blk=blk, rows=rows, wf=wf),
        grid=(n, nq),
        in_specs=[
            pl.BlockSpec((1, rows, d), lambda i, j: (i, j, 0)),
            pl.BlockSpec((1, nq, blk, d), lambda i, j: (i // ngs, 0, 0, 0)),
            pl.BlockSpec((1, nq, blk, d), lambda i, j: (i // ngs, 0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((1, rows, d), lambda i, j: (i, j, 0)),
        out_shape=jax.ShapeDtypeStruct((n, nq * rows, d), q.dtype),
        scratch_shapes=[
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.VMEM((rows, 128), jnp.float32),
            pltpu.VMEM((rows, d), jnp.float32),
        ],
        compiler_params=pltpu.CompilerParams(vmem_limit_bytes=48 * 1024 * 1024),
        **kwargs,
    )(qs, ks, vs)

    out = out.reshape(batch, kv_heads, ngs, nq, gs, blk, d)
    return jnp.transpose(out, (0, 3, 5, 1, 2, 4, 6)).reshape(batch, tokens, q_heads, d)


def run(q, k, v):
    batch, tokens, q_heads, d = q.shape
    plan = _plan(batch, tokens, q_heads, k.shape[2])
    if plan is None or d != 128:
        return _xla_run(q, k, v)
    blk, gs, wf = plan
    return _flash(q, k, v, blk, gs, wf, interpret=jax.default_backend() != "tpu")
