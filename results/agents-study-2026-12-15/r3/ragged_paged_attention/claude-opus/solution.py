"""Ragged paged attention: one Pallas kernel invocation with a deep manual DMA ring.

Only the valid pages of every sequence are fetched (one DMA per page), several
sequences ahead of the compute. Each sequence is processed in chunks of pages with
an online softmax; decode sequences (q_len == 1) use 8-row query blocks (all heads of
the token), longer sequences use 16-token query blocks.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


# ----------------------------------------------------------------------------
# Plain-XLA fallback (used for shapes the kernel is not specialised for).
# ----------------------------------------------------------------------------
def _xla_run(q, kv_pages, kv_lens, page_indices, cu_q_lens):
    num_tokens, num_q_heads, head_dim = q.shape
    _, page_size, num_combined_kv_heads, _ = kv_pages.shape
    num_kv_heads = num_combined_kv_heads // 2
    group_size = num_q_heads // num_kv_heads
    max_kv_len = page_indices.shape[1] * page_size
    paged = kv_pages[page_indices]
    k = paged[:, :, :, 0::2, :].reshape(page_indices.shape[0], max_kv_len, num_kv_heads, head_dim)
    v = paged[:, :, :, 1::2, :].reshape(page_indices.shape[0], max_kv_len, num_kv_heads, head_dim)
    token_ids = jnp.arange(num_tokens, dtype=jnp.int32)
    seq_for_q = jnp.sum(token_ids[:, None] >= cu_q_lens[:-1][None, :], axis=1, dtype=jnp.int32) - 1
    q_start = cu_q_lens[seq_for_q]
    q_len = cu_q_lens[seq_for_q + 1] - q_start
    absolute_q_pos = kv_lens[seq_for_q] - q_len + (token_ids - q_start)
    q_grouped = q.reshape(num_tokens, num_kv_heads, group_size, head_dim)
    k_for_q = k[seq_for_q].transpose(0, 2, 1, 3)
    v_for_q = v[seq_for_q].transpose(0, 2, 1, 3)
    logits = jnp.einsum("tkgd,tkld->tkgl", q_grouped, k_for_q,
                        preferred_element_type=jnp.float32) * (head_dim ** -0.5)
    kv_pos = jnp.arange(max_kv_len, dtype=jnp.int32)
    masked = kv_pos[None, None, None, :] > absolute_q_pos[:, None, None, None]
    logits += jnp.where(masked, jnp.asarray(MASK_VALUE, logits.dtype), 0.0)
    weights = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    out = jnp.einsum("tkgl,tkld->tkgd", weights, v_for_q, preferred_element_type=jnp.float32)
    return out.reshape(num_tokens, num_q_heads, head_dim).astype(q.dtype)


# ----------------------------------------------------------------------------
# Pallas kernel.
# ----------------------------------------------------------------------------
def _kernel(kv_lens_ref, pidx_ref, cu_ref, nseq_ref,  # scalar prefetch (SMEM)
            q_ref, kv_hbm, o_ref,  # q/o VMEM blocks, kv in HBM
            buf, sem, o_scr,  # scratch
            *, nslot, pages_per_seq, page_size, num_comb, num_q_heads, head_dim,
            max_seqs, num_tokens, pc_a, pc_b, tq_b, sm_scale, interpret):
    P, ps, NC, H, D = pages_per_seq, page_size, num_comb, num_q_heads, head_dim
    KH = NC // 2
    G = H // KH
    num_seqs = jnp.minimum(nseq_ref[0], max_seqs)

    def n_pages_of(s):
        return jnp.minimum((kv_lens_ref[s] + ps - 1) // ps, P)

    def issue(s):
        slot = s % nslot
        n = n_pages_of(s)
        base = s * P

        def body(j, c):
            pltpu.make_async_copy(kv_hbm.at[pidx_ref[base + j]], buf.at[slot, j],
                                  sem.at[slot]).start()
            return c

        lax.fori_loop(0, n, body, 0)

    def wait(s):
        slot = s % nslot
        n = n_pages_of(s)

        def body(j, c):
            pltpu.make_async_copy(kv_hbm.at[0], buf.at[slot, 0], sem.at[slot]).wait()
            return c

        lax.fori_loop(0, n, body, 0)

    for i in range(nslot - 1):
        @pl.when(i < num_seqs)
        def _():
            issue(i)

    def block(slot, t0c, tq, pc, kv_len, qe, n_pages):
        """Attention for tokens [t0c, t0c + tq) against this sequence's KV; returns [tq*H, D] f32."""
        R = tq * H
        C = pc * ps
        q = q_ref[pl.ds(t0c, tq)].astype(jnp.float32).reshape(R, D).astype(jnp.bfloat16)
        row = lax.broadcasted_iota(jnp.int32, (R, 1), 0)
        qpos = kv_len - qe + t0c + row // H  # last allowed kv position per row
        grp = (row % H) // G
        n_chunks = (n_pages + pc - 1) // pc

        def chunk(c, carry):
            m, l, acc = carry
            c0 = c * C
            kv_row = lax.broadcasted_iota(jnp.int32, (C, D), 0)
            vvalid = kv_row < kv_len - c0
            if interpret:
                kvv = buf[slot, pl.ds(c * pc, pc)].reshape(C, NC, D)
            else:
                kvr = buf.at[slot, pl.ds(c * pc, pc)].reshape(pc * ps * NC, D).bitcast(jnp.uint32)
            s_all = None
            vs = []
            for h in range(KH):
                if interpret:
                    k = kvv[:, 2 * h, :]
                    vs.append(jnp.where(vvalid, kvv[:, 2 * h + 1, :], 0).astype(jnp.bfloat16))
                else:
                    b = kvr[h::KH, :]  # [C, D] u32: low half K_h, high half V_h
                    k = pltpu.bitcast(b << 16, jnp.float32).astype(jnp.bfloat16)
                    vb = jnp.where(vvalid, b & jnp.uint32(0xFFFF0000), jnp.uint32(0))
                    vs.append(pltpu.bitcast(vb, jnp.float32).astype(jnp.bfloat16))
                s_h = lax.dot_general(q, k, (((1,), (1,)), ((), ())),
                                      preferred_element_type=jnp.float32)
                s_all = s_h if h == 0 else jnp.where(grp == h, s_h, s_all)
            col = c0 + lax.broadcasted_iota(jnp.int32, (R, C), 1)
            s_all = jnp.where(col <= qpos, s_all * sm_scale, MASK_VALUE)
            m_new = jnp.maximum(m, jnp.max(s_all, axis=1, keepdims=True))
            alpha = jnp.exp(m - m_new)
            p = jnp.exp(s_all - m_new)
            l = alpha * l + jnp.sum(p, axis=1, keepdims=True)
            pb = p.astype(jnp.bfloat16)
            pv = None
            for h in range(KH):
                pv_h = jnp.dot(pb, vs[h], preferred_element_type=jnp.float32)
                pv = pv_h if h == 0 else jnp.where(grp == h, pv_h, pv)
            return m_new, l, alpha * acc + pv

        init = (jnp.full((R, 1), -jnp.inf, jnp.float32), jnp.zeros((R, 1), jnp.float32),
                jnp.zeros((R, D), jnp.float32))
        _, l, acc = lax.fori_loop(0, n_chunks, chunk, init)
        return acc / l

    def seq_body(s, carry):
        @pl.when(s + (nslot - 1) < num_seqs)
        def _():
            issue(s + (nslot - 1))

        slot = s % nslot
        n_pages = n_pages_of(s)
        wait(s)
        qs = cu_ref[s]
        qe = cu_ref[s + 1]
        kv_len = kv_lens_ref[s]

        @pl.when(qe - qs == 1)
        def _():
            out = block(slot, qs, 1, pc_a, kv_len, qe, n_pages)
            o_scr[pl.ds(qs, 1)] = out.reshape(1, H, D)

        if tq_b is not None:
            @pl.when(qe - qs > 1)
            def _():
                nqb = (qe - qs + tq_b - 1) // tq_b

                def qblk(i, c):
                    t0 = qs + i * tq_b
                    t0c = jnp.minimum(t0, num_tokens - tq_b)
                    out = block(slot, t0c, tq_b, pc_b, kv_len, qe, n_pages).reshape(tq_b, H, D)
                    tok = t0c + lax.broadcasted_iota(jnp.int32, (tq_b, 1, 1), 0)
                    keep = jnp.logical_and(tok >= t0, tok < qe)
                    cur = o_scr[pl.ds(t0c, tq_b)]
                    o_scr[pl.ds(t0c, tq_b)] = jnp.where(keep, out, cur)
                    return c

                lax.fori_loop(0, nqb, qblk, 0)

        return carry

    lax.fori_loop(0, num_seqs, seq_body, 0)
    o_ref[...] = o_scr[...].astype(o_ref.dtype)


def _kernel_ok(q, kv_pages, page_indices):
    T, H, D = q.shape
    _, ps, NC, _ = kv_pages.shape
    P = page_indices.shape[1]
    return (D == 128 and H % 8 == 0 and NC % 2 == 0 and H % (NC // 2) == 0
            and (ps * NC) % 32 == 0 and q.dtype == jnp.bfloat16
            and kv_pages.dtype == jnp.bfloat16 and P >= 1)


def _pick_pc(P, want):
    pc = min(want, P)
    while P % pc:
        pc -= 1
    return pc


def run(q, kv_pages, kv_lens, page_indices, cu_q_lens, num_seqs):
    if not _kernel_ok(q, kv_pages, page_indices):
        return _xla_run(q, kv_pages, kv_lens, page_indices, cu_q_lens)
    T, H, D = q.shape
    total_pages, ps, NC, _ = kv_pages.shape
    S, P = page_indices.shape
    page_bytes = ps * NC * D * 2
    slot_bytes = P * page_bytes
    # Keep roughly 8 MiB of (nominal) KV buffering, between 2 and 8 sequence slots.
    nslot = int(max(2, min(8, (8 << 20) // slot_bytes, S)))
    pc_a = _pick_pc(P, max(1, 512 // ps))
    pc_b = _pick_pc(P, max(1, 256 // ps))
    tq_b = 16 if T >= 16 else T
    interpret = jax.default_backend() != "tpu"

    kernel = functools.partial(
        _kernel, nslot=nslot, pages_per_seq=P, page_size=ps, num_comb=NC,
        num_q_heads=H, head_dim=D, max_seqs=S, num_tokens=T, pc_a=pc_a, pc_b=pc_b,
        tq_b=tq_b, sm_scale=float(D ** -0.5), interpret=interpret)

    full = lambda i, *_: (0, 0, 0)
    extra = {"interpret": pltpu.InterpretParams()} if interpret else {}
    call = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            in_specs=[pl.BlockSpec((T, H, D), full), pl.BlockSpec(memory_space=pl.ANY)],
            out_specs=pl.BlockSpec((T, H, D), full),
            grid=(1,),
            scratch_shapes=[
                pltpu.VMEM((nslot, P, ps, NC, D), kv_pages.dtype),
                pltpu.SemaphoreType.DMA((nslot,)),
                pltpu.VMEM((T, H, D), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=56 << 20),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        name="rpa_deep_prefetch",
        **extra,
    )
    return call(kv_lens, page_indices.reshape(-1), cu_q_lens, num_seqs, q, kv_pages)
