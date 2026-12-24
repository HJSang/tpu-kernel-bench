"""Qwen3-4B decoder layer decode: XLA projections + ragged Pallas flash-decode attention.

The attention kernel streams only the valid prefix (0..seq_lens[b]-1) of each request's K/V cache
from HBM with a manually multi-buffered DMA ring that prefetches across request boundaries, so the
poisoned tail of the cache is never read (the baseline reads, and even copies, the full cache).
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def rope(x, positions):
    dim = x.shape[-1]
    j = jnp.arange(0, dim, 2, dtype=F32)
    freq = 1.0 / (THETA ** (j / dim))
    angle = positions.astype(F32)[..., None] * freq[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = dim // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attn_kernel(lens_ref, q_ref, kn_ref, vn_ref, kc_hbm, vc_hbm, o_ref,
                 kbuf, vbuf, sem, acc_sc, m_sc, l_sc, *,
                 batch, chunk, sub, piece, nslots, kv_heads, dim, group, scale, interpret):
    nq = kv_heads * group

    # Stale slot contents must be finite (masked V rows are multiplied by p == 0).
    kbuf[...] = jnp.zeros(kbuf.shape, kbuf.dtype)
    vbuf[...] = jnp.zeros(vbuf.shape, vbuf.dtype)

    def nch(b):
        return (lens_ref[b] + (chunk - 1)) // chunk

    def valid(b, c):
        return jnp.minimum(chunk, lens_ref[b] - c * chunk)

    def full_copies(b, c, slot):
        start = pl.multiple_of(c * chunk, chunk)
        return (pltpu.make_async_copy(kc_hbm.at[b, pl.ds(start, chunk)], kbuf.at[slot], sem.at[0, slot]),
                pltpu.make_async_copy(vc_hbm.at[b, pl.ds(start, chunk)], vbuf.at[slot], sem.at[1, slot]))

    def sub_copies(b, c, j, slot):
        start = pl.multiple_of(c * chunk + j * sub, sub)
        off = pl.multiple_of(j * sub, sub)
        return (pltpu.make_async_copy(kc_hbm.at[b, pl.ds(start, sub)], kbuf.at[slot, pl.ds(off, sub)],
                                      sem.at[0, slot]),
                pltpu.make_async_copy(vc_hbm.at[b, pl.ds(start, sub)], vbuf.at[slot, pl.ds(off, sub)],
                                      sem.at[1, slot]))

    def dma_chunk(b, c, slot, do_wait):
        r = valid(b, c)

        @pl.when(r == chunk)
        def _():
            for cp in full_copies(b, c, slot):
                cp.wait() if do_wait else cp.start()

        @pl.when(r < chunk)
        def _():
            def body(j, carry):
                for cp in sub_copies(b, c, j, slot):
                    cp.wait() if do_wait else cp.start()
                return carry
            lax.fori_loop(0, (r + sub - 1) // sub, body, 0)

    def advance(pb, pc):
        pc = pc + 1

        def cond(st):
            b, c = st
            return jnp.logical_and(b < batch, c >= nch(jnp.minimum(b, batch - 1)))

        def body(st):
            b, _ = st
            return b + 1, jnp.int32(0)

        return lax.while_loop(cond, body, (pb, pc))

    def issue(pb, pc, slot):
        live = pb < batch

        @pl.when(live)
        def _():
            dma_chunk(pb, pc, slot, False)
        nb, ncur = advance(pb, pc)
        return jnp.where(live, nb, pb), jnp.where(live, ncur, pc)

    # Prologue: fill nslots - 1 slots.
    pb, pc = advance(jnp.int32(0), jnp.int32(-1))
    for s in range(nslots - 1):
        pb, pc = issue(pb, pc, s)

    def round_scores(s):
        s = s.astype(BF16).astype(F32) * scale
        return s.astype(BF16).astype(F32)

    rows = piece * kv_heads

    def batch_body(b, carry):
        g, pb, pc = carry
        q = q_ref[b]                                  # (nq, dim) bf16, head h uses kv head h // group
        kn = kn_ref[b].astype(F32)                    # (nq, dim): new K, repeated per q head
        s_new = round_scores(jnp.sum(q.astype(F32) * kn, axis=1, keepdims=True))
        m_sc[...] = s_new
        l_sc[...] = jnp.ones_like(s_new)
        acc_sc[...] = vn_ref[b].astype(F32)

        def chunk_body(c, carry):
            g, pb, pc = carry
            pb, pc = issue(pb, pc, (g + nslots - 1) % nslots)
            slot = g % nslots
            dma_chunk(b, c, slot, True)
            r = valid(b, c)
            if interpret:
                def load(buf, pi):
                    return buf[slot, pl.ds(pi * piece, piece)].reshape(rows, dim)
            else:
                kref = kbuf.at[slot].reshape(chunk * kv_heads, dim)   # row = token * kv_heads + kv head
                vref = vbuf.at[slot].reshape(chunk * kv_heads, dim)

                def load(buf, pi):
                    ref = kref if buf is kbuf else vref
                    return ref[pl.ds(pi * rows, rows), :]
            for pi in range(chunk // piece):
                @pl.when(pi * piece < r)
                def _():
                    k = load(kbuf, pi)
                    v = load(vbuf, pi)
                    s = lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
                    s = round_scores(s)                            # (nq, rows)
                    col = lax.broadcasted_iota(jnp.int32, s.shape, 1)
                    row = lax.broadcasted_iota(jnp.int32, s.shape, 0)
                    if kv_heads & (kv_heads - 1) == 0 and group & (group - 1) == 0:
                        head_ok = (col & (kv_heads - 1)) == (row >> (group.bit_length() - 1))
                    else:
                        head_ok = (col % kv_heads) == (row // group)
                    ok = jnp.logical_and(head_ok, col < (r - pi * piece) * kv_heads)
                    s = jnp.where(ok, s, -jnp.inf)
                    m_prev = m_sc[...]
                    m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
                    alpha = jnp.exp(m_prev - m_new)
                    p = jnp.exp(s - m_new)
                    l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
                    acc_sc[...] = alpha * acc_sc[...] + jnp.dot(p.astype(BF16), v,
                                                                preferred_element_type=F32)
                    m_sc[...] = m_new
            return g + 1, pb, pc

        g, pb, pc = lax.fori_loop(0, nch(b), chunk_body, (g, pb, pc))
        o_ref[b] = (acc_sc[...] / l_sc[...]).astype(o_ref.dtype)
        return g, pb, pc

    lax.fori_loop(0, batch, batch_body, (jnp.int32(0), pb, pc))


def attention(seq_lens, q, k_new, v_new, k_cache, v_cache):
    batch, capacity, kv_heads, dim = k_cache.shape
    nq = q.shape[1]
    group = nq // kv_heads
    chunk = min(512, capacity)
    sub = min(64, chunk)
    while capacity % sub:
        sub //= 2
    while chunk % sub:
        chunk -= sub
    piece = min(128, chunk)
    while chunk % piece:
        piece //= 2
    nslots = 3
    kn = jnp.repeat(k_new, group, axis=1)   # (batch, nq, dim)
    vn = jnp.repeat(v_new, group, axis=1)

    kernel = functools.partial(_attn_kernel, batch=batch, chunk=chunk, sub=sub, piece=piece,
                               nslots=nslots, kv_heads=kv_heads, dim=dim, group=group,
                               scale=float(dim) ** -0.5,
                               interpret=jax.default_backend() != "tpu")
    full = lambda shape: pl.BlockSpec(shape, lambda i, lens: (0,) * len(shape))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[full(q.shape), full(kn.shape), full(vn.shape),
                  pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=full((batch, nq, dim)),
        scratch_shapes=[
            pltpu.VMEM((nslots, chunk, kv_heads, dim), k_cache.dtype),
            pltpu.VMEM((nslots, chunk, kv_heads, dim), v_cache.dtype),
            pltpu.SemaphoreType.DMA((2, nslots)),
            pltpu.VMEM((nq, dim), F32),
            pltpu.VMEM((nq, 1), F32),
            pltpu.VMEM((nq, 1), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, nq, dim), q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(seq_lens.astype(jnp.int32), q, kn, vn, k_cache, v_cache)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]

    attn = attention(seq_lens, q, k, v, k_cache, v_cache)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
