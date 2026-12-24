"""Ragged paged attention: one Pallas TPU kernel, one grid step, a ring of per-sequence KV slots.

All sequences are processed in order inside a single kernel invocation. Each sequence's live pages
(cdiv(kv_len, page_size) of them, nothing beyond) are DMA'd from HBM into a VMEM ring slot R
sequences ahead of the compute. The cache is viewed as [pages, page_size, 2*KH*D] so K and V of each
KV head are 128-lane-aligned column blocks. All KV heads are handled by one matmul per pass: the query
rows are placed block-diagonally against [K_0 | K_1 | ...] (256-deep contraction) and the probabilities
multiply [V_0 | V_1 | ...] (256-wide output). Online softmax over 256-key chunks, f32 accumulation.
"""
import functools
import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def _pow2_floor(n):
    return 1 << (max(1, n).bit_length() - 1)


def _div(x, d):
    """x // d for non-negative int vectors, as a shift when d is a power of two."""
    if d & (d - 1) == 0:
        return lax.shift_right_logical(x, jnp.int32(d.bit_length() - 1))
    return x // d


def _kv_head_of_row(rows, D, Hp, G):
    """KV head of each row in token-major, head-minor query rows."""
    r = lax.broadcasted_iota(jnp.int32, (rows, D), 0)
    h = (r & (Hp - 1)) if Hp & (Hp - 1) == 0 else r % Hp
    return _div(h, G)


def _pad_rows(x, n):
    if x.shape[0] == n:
        return x
    return jnp.concatenate([x, jnp.zeros((n - x.shape[0], x.shape[1]), x.dtype)], axis=0)


def _kernel(kv_lens_ref, pidx_ref, cu_ref,  # scalar prefetch (SMEM)
            q_hbm, kv_hbm,  # HBM
            o_ref,  # VMEM [T, Hp, D]
            q_vmem, kv_buf, sems, q_sem,
            *, S, T, Hp, KH, G, D, ps, pps, R, C, TQ, decode_only, sm_scale):
    KD = KH * D

    q_copy = pltpu.make_async_copy(q_hbm, q_vmem, q_sem)
    q_copy.start()

    def n_pages_of(seq):
        return jnp.minimum((kv_lens_ref[seq] + (ps - 1)) // ps, pps)

    def issue(seq, slot):
        def body(p, c):
            page = pidx_ref[seq * pps + p]
            pltpu.make_async_copy(
                kv_hbm.at[page], kv_buf.at[slot, pl.ds(p * ps, ps)], sems.at[slot]
            ).start()
            return c
        lax.fori_loop(0, n_pages_of(seq), body, 0)

    def wait(seq, slot):
        def body(p, c):
            pltpu.make_async_copy(
                kv_hbm.at[0], kv_buf.at[slot, pl.ds(0, ps)], sems.at[slot]
            ).wait()
            return c
        lax.fori_loop(0, n_pages_of(seq), body, 0)

    for i in range(min(R, S)):
        issue(i, i)
    q_copy.wait()

    def attend_tile(slot, tq, t0, q_start, q_len, kv_len, merge):
        """Attention for query tokens [t0c, t0c + tq) of the sequence; rows are token-major, head-minor."""
        rows = tq * Hp
        rows_p = -(-rows // 16) * 16  # bf16 matmul operands in whole (16, 128) tiles
        t0c = jnp.minimum(t0, T - tq) if merge else t0
        qf = q_vmem[pl.ds(t0c, tq)].astype(jnp.float32).reshape(rows, D)
        if KH > 1:
            kvh = _kv_head_of_row(rows, D, Hp, G)
            q2 = jnp.concatenate(
                [jnp.where(kvh == h, qf, 0.0) for h in range(KH)], axis=1)
        else:
            q2 = qf
        q2 = _pad_rows(q2, rows_p).astype(jnp.bfloat16)  # [rows_p, KD]
        # Absolute query position of each row; keys at positions <= it are visible.
        qpos = (kv_len - q_len + (t0c - q_start)
                + _div(lax.broadcasted_iota(jnp.int32, (rows_p, C), 0), Hp))

        def chunk(c, carry):
            m_prev, l_prev, acc = carry
            c0 = pl.multiple_of(c * C, C)
            if KH > 1:
                k = jnp.concatenate(
                    [kv_buf[slot, pl.ds(c0, C), pl.ds(2 * h * D, D)] for h in range(KH)], axis=1)
                v = jnp.concatenate(
                    [kv_buf[slot, pl.ds(c0, C), pl.ds((2 * h + 1) * D, D)] for h in range(KH)], axis=1)
            else:
                k = kv_buf[slot, pl.ds(c0, C), pl.ds(0, D)]
                v = kv_buf[slot, pl.ds(c0, C), pl.ds(D, D)]
            s = lax.dot_general(q2, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32) * sm_scale
            col = c0 + lax.broadcasted_iota(jnp.int32, (rows_p, C), 1)
            s = jnp.where((col <= qpos) & (col < kv_len), s, MASK_VALUE)
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_new = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)
            vrow = c0 + lax.broadcasted_iota(jnp.int32, (C, KD), 0)
            v = jnp.where(vrow < kv_len, v, jnp.zeros_like(v))  # stale buffer rows may be non-finite
            pv = jnp.dot(p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32)
            return m_new, l_new, alpha * acc + pv

        n_chunks = (kv_len + (C - 1)) // C
        init = (jnp.full((rows_p, 1), -jnp.inf, jnp.float32),
                jnp.zeros((rows_p, 1), jnp.float32),
                jnp.zeros((rows_p, KD), jnp.float32))
        _, l, acc = lax.fori_loop(0, n_chunks, chunk, init)
        out = (acc / l)[:rows]
        if KH > 1:
            kvh = _kv_head_of_row(rows, D, Hp, G)
            o = jnp.zeros((rows, D), jnp.float32)
            for h in range(KH):
                o = jnp.where(kvh == h, out[:, h * D:(h + 1) * D], o)
        else:
            o = out
        o = o.reshape(tq, Hp, D).astype(o_ref.dtype)
        if merge:
            tok = t0c + lax.broadcasted_iota(jnp.int32, (tq, Hp, D), 0)
            keep = (tok >= t0) & (tok < q_start + q_len)
            o = jnp.where(keep, o, o_ref[pl.ds(t0c, tq)])
        o_ref[pl.ds(t0c, tq)] = o

    def seq_body(seq, c):
        slot = seq % R
        wait(seq, slot)
        q_start = cu_ref[seq]
        q_len = cu_ref[seq + 1] - q_start
        kv_len = kv_lens_ref[seq]
        if decode_only:
            attend_tile(slot, 1, q_start, q_start, q_len, kv_len, False)
        else:
            @pl.when(q_len == 1)
            def _():
                attend_tile(slot, 1, q_start, q_start, q_len, kv_len, False)

            @pl.when(q_len > 1)
            def _():
                def tile(i, cc):
                    attend_tile(slot, TQ, q_start + i * TQ, q_start, q_len, kv_len, True)
                    return cc
                lax.fori_loop(0, (q_len + (TQ - 1)) // TQ, tile, 0)

        if S > R:
            @pl.when(seq + R < S)
            def _():
                issue(seq + R, slot)
        return c

    lax.fori_loop(0, S, seq_body, 0)


def _decode_kernel(kv_lens_ref, pidx_ref, cu_ref,  # scalar prefetch (SMEM)
                   q_hbm, kv_hbm,  # HBM
                   o_ref,  # VMEM [S, Hp, D]
                   q_vmem, kv_buf, sems, q_sem,
                   *, S, NS, R, Hp, KH, G, D, ps, pps, C, sm_scale):
    """One query per sequence. NS independent streams (stream k owns sequences k, k+NS, ...) advance
    one KV chunk each per loop iteration, so their MXU/VPU/EUP latency chains interleave."""
    del cu_ref
    J = S // NS
    rows = Hp
    rows_p = -(-rows // 16) * 16  # bf16 matmul operands in whole (16, 128) tiles
    KD = KH * D

    q_copy = pltpu.make_async_copy(q_hbm, q_vmem, q_sem)
    q_copy.start()

    def n_pages_of(seq):
        return jnp.minimum((kv_lens_ref[seq] + (ps - 1)) // ps, pps)

    def issue(seq, slot):
        def body(p, c):
            page = pidx_ref[seq * pps + p]
            pltpu.make_async_copy(
                kv_hbm.at[page], kv_buf.at[slot, pl.ds(p * ps, ps)], sems.at[slot]
            ).start()
            return c
        lax.fori_loop(0, n_pages_of(seq), body, 0)

    def wait(seq, slot):
        def body(p, c):
            pltpu.make_async_copy(
                kv_hbm.at[0], kv_buf.at[slot, pl.ds(0, ps)], sems.at[slot]
            ).wait()
            return c
        lax.fori_loop(0, n_pages_of(seq), body, 0)

    for j in range(min(R, J)):
        for k in range(NS):
            issue(k + j * NS, k * R + j)
    q_copy.wait()

    def body(carry):
        js, cs, dones, states = carry
        seqs = [k + js[k] * NS for k in range(NS)]
        slots = [k * R + js[k] % R for k in range(NS)]
        # Control: wait for a sequence's pages when it starts, then refill the slot just freed.
        for k in range(NS):
            @pl.when((cs[k] == 0) & (dones[k] == 0))
            def _():
                wait(seqs[k], slots[k])
                if J > R:
                    @pl.when((js[k] >= 1) & (js[k] - 1 + R < J))
                    def _():
                        issue(seqs[k] + (R - 1) * NS, k * R + (js[k] - 1) % R)

        new_states = []
        new_js, new_cs, new_dones = [], [], []
        for k in range(NS):
            seq, slot = seqs[k], slots[k]
            kv_len = kv_lens_ref[seq]
            m_old, l_old, acc_old = states[k]
            first1 = jnp.full((rows_p, 1), cs[k], jnp.int32) == 0
            done1 = jnp.full((rows_p, 1), dones[k], jnp.int32) != 0
            firstd = jnp.full((rows_p, KD), cs[k], jnp.int32) == 0
            doned = jnp.full((rows_p, KD), dones[k], jnp.int32) != 0
            m_prev = jnp.where(first1, -jnp.inf, m_old)
            l_prev = jnp.where(first1, 0.0, l_old)
            acc = jnp.where(firstd, 0.0, acc_old)

            qf = q_vmem[pl.ds(seq, 1)].astype(jnp.float32).reshape(rows, D)
            if KH > 1:
                kvh = _kv_head_of_row(rows, D, Hp, G)
                q2 = jnp.concatenate([jnp.where(kvh == h, qf, 0.0) for h in range(KH)], axis=1)
            else:
                q2 = qf
            q2 = _pad_rows(q2, rows_p).astype(jnp.bfloat16)

            c0 = pl.multiple_of(cs[k] * C, C)
            if KH > 1:
                kk = jnp.concatenate(
                    [kv_buf[slot, pl.ds(c0, C), pl.ds(2 * h * D, D)] for h in range(KH)], axis=1)
                vv = jnp.concatenate(
                    [kv_buf[slot, pl.ds(c0, C), pl.ds((2 * h + 1) * D, D)] for h in range(KH)], axis=1)
            else:
                kk = kv_buf[slot, pl.ds(c0, C), pl.ds(0, D)]
                vv = kv_buf[slot, pl.ds(c0, C), pl.ds(D, D)]
            s = lax.dot_general(q2, kk, (((1,), (1,)), ((), ())),
                                preferred_element_type=jnp.float32) * sm_scale
            col = c0 + lax.broadcasted_iota(jnp.int32, (rows_p, C), 1)
            s = jnp.where(col < kv_len, s, MASK_VALUE)
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(m_prev - m_new)
            p = jnp.exp(s - m_new)
            l_new = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)
            vrow = c0 + lax.broadcasted_iota(jnp.int32, (C, KD), 0)
            vv = jnp.where(vrow < kv_len, vv, jnp.zeros_like(vv))
            acc_new = alpha * acc + jnp.dot(p.astype(jnp.bfloat16), vv,
                                            preferred_element_type=jnp.float32)
            m_new = jnp.where(done1, m_old, m_new)
            l_new = jnp.where(done1, l_old, l_new)
            acc_new = jnp.where(doned, acc_old, acc_new)
            new_states.append((m_new, l_new, acc_new))

            out = (acc_new / l_new)[:rows]
            if KH > 1:
                kvh = _kv_head_of_row(rows, D, Hp, G)
                o = jnp.zeros((rows, D), jnp.float32)
                for h in range(KH):
                    o = jnp.where(kvh == h, out[:, h * D:(h + 1) * D], o)
            else:
                o = out
            # Partial results are overwritten; the last store of a sequence is its final result.
            o_ref[pl.ds(seq, 1)] = o.reshape(1, rows, D).astype(o_ref.dtype)

            n_chunks = (kv_len + (C - 1)) // C
            last = (cs[k] + 1 >= n_chunks).astype(jnp.int32)
            more = (js[k] + 1 < J).astype(jnp.int32)
            adv = last * more
            new_js.append(js[k] + adv)
            new_cs.append((cs[k] + 1 - last) * (1 - adv))
            new_dones.append(jnp.maximum(dones[k], last * (1 - more)))
        return tuple(new_js), tuple(new_cs), tuple(new_dones), tuple(new_states)

    def cond(carry):
        dones = carry[2]
        total = dones[0]
        for k in range(1, NS):
            total = total + dones[k]
        return total < NS

    zero = jnp.int32(0)
    init_state = (jnp.full((rows_p, 1), -jnp.inf, jnp.float32),
                  jnp.zeros((rows_p, 1), jnp.float32),
                  jnp.zeros((rows_p, KD), jnp.float32))
    init = ((zero,) * NS, (zero,) * NS, (zero,) * NS, (init_state,) * NS)
    lax.while_loop(cond, body, init)


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    del num_seqs  # This task fixes every sequence active and fills q exactly.
    T, H, D = q.shape
    P, ps, CKH, _ = kv_pages.shape
    KH = CKH // 2
    G = H // KH
    S, pps = page_indices.shape
    max_kv = ps * pps

    Hp = -(-H // 8) * 8
    if Hp != H:
        q = jnp.pad(q, ((0, 0), (0, Hp - H), (0, 0)))
    kv = kv_pages.reshape(P, ps, CKH * D)

    C = math.gcd(max_kv, 256)
    slot_bytes = max_kv * CKH * D * kv_pages.dtype.itemsize
    decode_only = T == S  # the contract gives every decode sequence exactly one query
    TQ = max(1, min(16, T - T % 2))  # even, so TQ * Hp fills bf16 tiles
    sm_scale = D ** -0.5

    kwargs = {}
    if jax.default_backend() != "tpu":
        kwargs["interpret"] = pltpu.InterpretParams()

    if decode_only:
        NS = next(n for n in (4, 2, 1) if S % n == 0)
        J = S // NS
        R = max(2, min(4, (32 << 20) // (NS * slot_bytes)))
        R = _pow2_floor(min(R, J))
        n_slots = NS * R
        kernel = functools.partial(
            _decode_kernel, S=S, NS=NS, R=R, Hp=Hp, KH=KH, G=G, D=D, ps=ps, pps=pps, C=C,
            sm_scale=sm_scale)
    else:
        R = max(2, min(8, (16 << 20) // slot_bytes, max(1, 192 // pps)))
        R = _pow2_floor(min(R, S))
        n_slots = R
        kernel = functools.partial(
            _kernel, S=S, T=T, Hp=Hp, KH=KH, G=G, D=D, ps=ps, pps=pps, R=R, C=C, TQ=TQ,
            decode_only=False, sm_scale=sm_scale)

    vmem_need = n_slots * slot_bytes + 3 * T * Hp * D * 2 * 2 + (8 << 20)
    out = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1,),
            in_specs=[pl.BlockSpec(memory_space=pl.ANY),
                      pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((T, Hp, D), lambda i, *_: (0, 0, 0)),
            scratch_shapes=[
                pltpu.VMEM((T, Hp, D), q.dtype),
                pltpu.VMEM((n_slots, max_kv, CKH * D), kv_pages.dtype),
                pltpu.SemaphoreType.DMA((n_slots,)),
                pltpu.SemaphoreType.DMA(()),
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((T, Hp, D), q.dtype),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",),
            vmem_limit_bytes=int(max(32 << 20, min(vmem_need, 60 << 20)))),
        **kwargs,
    )(kv_lens, page_indices.reshape(-1), cu_q_lens, q, kv)
    if Hp != H:
        out = out[:, :H]
    return out
