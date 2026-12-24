"""Ragged paged attention: split-KV Pallas TPU kernel with a page-DMA ring.

Work is flattened into items (query block, KV chunk).  Each item DMAs only the
pages it needs into a ring slot, computes an unnormalised partial softmax
(m, l, acc) against the combined (interleaved K/V) page rows, and stores it.
A vectorised merge combines the partials per query block.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
_U = 4            # items computed per loop iteration (independent chains)
_RING = 16        # ring slots (items in flight)
_CHUNK_TOKENS = 256


def _cdiv(a, b):
    return (a + b - 1) // b


def _kernel(kv_lens_ref, pidx_ref, cu_ref,          # scalar prefetch
            q_ref, kv_hbm,                           # inputs
            o_ref,                                   # output
            ring, sems, m_ref, l_ref, acc_ref, q_scr, o_scr,
            it_b, it_c, it_s, it_n, qb_t0, qb_qp,    # SMEM tables
            *, T, S, H, C, G, D, ps, pps, CP, NC, TQ, QBMAX, R, scale):
    RW = TQ * H
    CT = CP * ps
    PROWS = ps * C
    W = CP * PROWS
    DUMMY = QBMAX

    # Ring slots that are never fully written must hold finite values
    # (zeroed before any DMA targets the ring).
    ring[...] = jnp.zeros(ring.shape, ring.dtype)

    # ---------------- build work tables (scalar) ----------------
    def seq_body(s, carry):
        q_start = cu_ref[s]
        q_len = cu_ref[s + 1] - q_start
        kv_len = kv_lens_ref[s]
        nqb = _cdiv(q_len, TQ)

        def qb_body(j, carry):
            nb, ni = carry
            lt0 = j * TQ
            t1 = jnp.minimum(lt0 + TQ, q_len)
            kv_hi = kv_len - q_len + t1
            nc = _cdiv(kv_hi, CT)
            npages = _cdiv(kv_hi, ps)
            qb_t0[nb] = q_start + lt0
            qb_qp[nb] = kv_len - q_len + lt0

            def c_body(c, ni):
                it_b[ni] = nb
                it_c[ni] = c
                it_s[ni] = s
                it_n[ni] = jnp.minimum(CP, npages - c * CP)
                return ni + 1

            ni = lax.fori_loop(0, nc, c_body, ni)
            return nb + 1, ni

        return lax.fori_loop(0, nqb, qb_body, carry)

    n_qb, n_items = lax.fori_loop(0, S, seq_body, (jnp.int32(0), jnp.int32(0)))
    for u in range(_U):
        it_b[n_items + u] = DUMMY
        it_c[n_items + u] = 0
        it_s[n_items + u] = 0
        it_n[n_items + u] = 0
    qb_t0[DUMMY] = 0
    qb_qp[DUMMY] = 0

    # ---------------- DMA helpers ----------------
    def issue(i):
        s = it_s[i]
        base = s * pps + it_c[i] * CP
        slot = i % R

        def body(p, _):
            page = pidx_ref[base + p]
            pltpu.make_async_copy(
                kv_hbm.at[page], ring.at[slot, pl.ds(p * PROWS, PROWS)],
                sems.at[slot]).start()
            return 0

        lax.fori_loop(0, it_n[i], body, 0)

    def wait(i):
        slot = i % R

        def body(p, _):
            pltpu.make_async_copy(
                kv_hbm.at[0], ring.at[slot, pl.ds(0, PROWS)],
                sems.at[slot]).wait()
            return 0

        lax.fori_loop(0, it_n[i], body, 0)

    # Start the first fetches before the (vector) initialisation.
    def first_issue(j, _):
        @pl.when(j < n_items)
        def _():
            issue(j)
        return 0

    lax.fori_loop(0, R, first_issue, 0)

    # ---------------- init ----------------
    m_ref[...] = jnp.full(m_ref.shape, MASK_VALUE, jnp.float32)
    if TQ > 1:
        q_scr[pl.ds(0, T)] = q_ref[...]
        q_scr[pl.ds(T, TQ)] = jnp.zeros((TQ, H, D), q_scr.dtype)

    # ---------------- per-item compute ----------------
    row = lax.broadcasted_iota(jnp.int32, (RW, W), 0)
    col = lax.broadcasted_iota(jnp.int32, (RW, W), 1)
    head_ok = (col % C) == 2 * ((row % H) // G)
    dpos = col // C - row // H

    def compute(i):
        b = it_b[i]
        c = it_c[i]
        slot = i % R
        t0 = qb_t0[b]
        lim = qb_qp[b] - c * CT
        if TQ == 1:
            q = q_ref[t0]
        else:
            q = q_scr[pl.ds(t0, TQ)].astype(jnp.float32).reshape(RW, D)
            q = q.astype(jnp.bfloat16)
        kv = ring[slot]
        s = lax.dot_general(q, kv, (((1,), (1,)), ((), ())),
                            preferred_element_type=jnp.float32)
        valid = jnp.logical_and(head_ok, dpos <= lim)
        s = jnp.where(valid, s * scale, MASK_VALUE)
        m = jnp.max(s, axis=1, keepdims=True)
        p = jnp.exp(s - m)
        l = jnp.sum(p, axis=1, keepdims=True)
        # Shift K column 2g -> V column 2g+1 (p_sh[:, j] = p[:, j-1]); the
        # select makes this independent of the hardware rotate direction.
        cid = lax.broadcasted_iota(jnp.int32, (1, W), 1)
        fwd = pltpu.roll(cid, 1, 1) == jnp.where(cid == 0, W - 1, cid - 1)
        p = jnp.where(fwd, pltpu.roll(p, 1, 1), pltpu.roll(p, W - 1, 1))
        pv = jnp.dot(p.astype(kv.dtype), kv, preferred_element_type=jnp.float32)
        acc_ref[b, c] = pv
        m_ref[b, c] = jnp.broadcast_to(m, (RW, 128))
        l_ref[b, c] = jnp.broadcast_to(l, (RW, 128))

    def loop_body(it, _):
        i0 = it * _U
        for u in range(_U):
            wait(i0 + u)
        for u in range(_U):
            compute(i0 + u)
        for u in range(_U):
            j = i0 + u + R

            @pl.when(j < n_items)
            def _():
                issue(j)
        return 0

    lax.fori_loop(0, _cdiv(n_items, _U), loop_body, 0)

    # ---------------- merge ----------------
    def merge(bsl):
        ms = [m_ref[bsl, c] for c in range(NC)]
        mx = ms[0]
        for c in range(1, NC):
            mx = jnp.maximum(mx, ms[c])
        L = None
        A = None
        for c in range(NC):
            ok = ms[c] > 0.5 * MASK_VALUE
            a = jnp.exp(ms[c] - mx)
            lc = jnp.where(ok, a * l_ref[bsl, c], 0.0)
            ac = jnp.where(ok, a * acc_ref[bsl, c], 0.0)
            L = lc if L is None else L + lc
            A = ac if A is None else A + ac
        return A / L

    if TQ == 1:
        GB = math.gcd(T, 4)

        def mbody(g, _):
            b0 = pl.multiple_of(g * GB, GB)
            out = merge(pl.ds(b0, GB))            # (GB, H, 128)
            o_ref[pl.ds(b0, GB)] = out.astype(o_ref.dtype)
            return 0

        lax.fori_loop(0, T // GB, mbody, 0)
    else:
        def mbody(b, _):
            out = merge(b)                        # (RW, 128)
            o_scr[pl.ds(qb_t0[b], TQ)] = out.reshape(TQ, H, D)
            return 0

        lax.fori_loop(0, n_qb, mbody, 0)
        o_ref[...] = o_scr[pl.ds(0, T)].astype(o_ref.dtype)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    del num_seqs  # all sequences active in this task
    T, H, D = q.shape
    NP, ps, C, _ = kv_pages.shape
    S, pps = page_indices.shape
    KVH = C // 2
    G = H // KVH

    TQ = 1 if (T == S or H % 8 != 0) else max(1, min(128 // H, T))
    CP = max(1, min(pps, _CHUNK_TOKENS // ps))
    NC = _cdiv(pps, CP)
    QBMAX = T if TQ == 1 else S + _cdiv(T, TQ)
    IMAX = QBMAX * NC + _U
    R = max(1, min(_RING, IMAX))
    RW = TQ * H
    W = CP * ps * C

    kv_flat = kv_pages.reshape(NP, ps * C, D)
    pidx = page_indices.reshape(-1)

    kernel = functools.partial(
        _kernel, T=T, S=S, H=H, C=C, G=G, D=D, ps=ps, pps=pps, CP=CP, NC=NC,
        TQ=TQ, QBMAX=QBMAX, R=R, scale=float(D) ** -0.5)

    full = lambda i, *_: (0, 0, 0)
    scratch = [
        pltpu.VMEM((R, W, D), kv_pages.dtype),
        pltpu.SemaphoreType.DMA((R,)),
        pltpu.VMEM((QBMAX + 1, NC, RW, 128), jnp.float32),
        pltpu.VMEM((QBMAX + 1, NC, RW, 128), jnp.float32),
        pltpu.VMEM((QBMAX + 1, NC, RW, D), jnp.float32),
        pltpu.VMEM((T + TQ, H, D) if TQ > 1 else (8, H, D), q.dtype),
        pltpu.VMEM((T + TQ, H, D) if TQ > 1 else (8, H, D), jnp.float32),
        pltpu.SMEM((IMAX,), jnp.int32),
        pltpu.SMEM((IMAX,), jnp.int32),
        pltpu.SMEM((IMAX,), jnp.int32),
        pltpu.SMEM((IMAX,), jnp.int32),
        pltpu.SMEM((QBMAX + 1,), jnp.int32),
        pltpu.SMEM((QBMAX + 1,), jnp.int32),
    ]
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec((T, H, D), full),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((T, H, D), full),
            scratch_shapes=scratch,
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=56 * 1024 * 1024),
        **extra,
    )(kv_lens, pidx, cu_q_lens, q, kv_flat)
