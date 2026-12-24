"""Qwen3-4B decoder layer decode: XLA projections/MLP + ragged flash-decode Pallas attention.

The attention kernel streams only the visible KV blocks (ceil(seq_len/TK) blocks per request) from
HBM with manual multi-buffered DMAs over a flattened (request, block) list, so cache slots past
seq_len (and the baseline's cache concatenation copy) are never touched.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NBUF = 3
NEG = -1e30


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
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


def _pick_tk(capacity):
    for tk in (256, 128, 64, 32, 16, 8):
        if capacity % tk == 0:
            return tk
    return capacity


def _attn_kernel(seq_ref, bb_ref, bj_ref, meta_ref,            # scalar prefetch (SMEM)
                 qbd_ref, knew_ref, vnew_ref,                    # VMEM inputs
                 k_hbm, v_hbm,                                   # HBM caches [B, cap, KVW]
                 o_ref,                                          # VMEM output [B, QH, KVW]
                 kbuf, vbuf, sem, m_sc, l_sc, acc_sc,
                 *, tk, group, dim, kv_heads, scale):
    total = meta_ref[0]
    qh = group * kv_heads

    def copies(g, slot):
        b = bb_ref[g]
        j = bj_ref[g]
        ck = pltpu.make_async_copy(k_hbm.at[b, pl.ds(j * tk, tk), :], kbuf.at[slot], sem.at[0, slot])
        cv = pltpu.make_async_copy(v_hbm.at[b, pl.ds(j * tk, tk), :], vbuf.at[slot], sem.at[1, slot])
        return ck, cv

    for i in range(NBUF - 1):
        @pl.when(i < total)
        def _():
            ck, cv = copies(i, i)
            ck.start()
            cv.start()

    def round_scores(s):
        return (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)

    def body(g, carry):
        slot = g % NBUF
        nxt = g + (NBUF - 1)

        @pl.when(nxt < total)
        def _():
            ck, cv = copies(nxt, nxt % NBUF)
            ck.start()
            cv.start()

        b = bb_ref[g]
        j = bj_ref[g]
        seq = seq_ref[b]
        nb = jnp.maximum((seq + tk - 1) // tk, 1)

        @pl.when(j == 0)
        def _():
            m_sc[...] = jnp.full(m_sc.shape, NEG, F32)
            l_sc[...] = jnp.zeros(l_sc.shape, F32)
            acc_sc[...] = jnp.zeros(acc_sc.shape, F32)

        ck, cv = copies(g, slot)
        ck.wait()
        cv.wait()

        q = qbd_ref[b]                                   # [QH, KVW] bf16 block-diagonal
        kb = kbuf[slot]                                  # [tk, KVW]
        s = jax.lax.dot_general(q, kb, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = round_scores(s)                              # [QH, tk]
        pos = j * tk + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
        mask = pos < seq
        s = jnp.where(mask, s, NEG)
        m_old = m_sc[...]
        m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_old - m_new)
        p = jnp.where(mask, jnp.exp(s - m_new), 0.0)
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.dot(p.astype(BF16), vbuf[slot], preferred_element_type=F32)   # [QH, KVW]
        acc_sc[...] = alpha * acc_sc[...] + pv
        m_sc[...] = m_new

        @pl.when(j == nb - 1)
        def _():
            kn = knew_ref[pl.ds(b, 1), :].astype(F32)    # [1, KVW]
            vn = vnew_ref[pl.ds(b, 1), :].astype(F32)
            s_new = round_scores(jnp.sum(q.astype(F32) * kn, axis=1, keepdims=True))  # [QH, 1]
            m_o = m_sc[...]
            m_f = jnp.maximum(m_o, s_new)
            a = jnp.exp(m_o - m_f)
            p_new = jnp.exp(s_new - m_f)
            l_f = a * l_sc[...] + p_new
            p_new_b = p_new.astype(BF16).astype(F32)
            acc = a * acc_sc[...] + p_new_b * vn
            out_full = acc * (1.0 / l_f)                 # [QH, KVW]
            row_head = jax.lax.broadcasted_iota(jnp.int32, (qh, dim), 0) // group
            out = jnp.zeros((qh, dim), F32)
            for h in range(kv_heads):
                out = out + jnp.where(row_head == h, out_full[:, h * dim:(h + 1) * dim], 0.0)
            o_ref[b] = out.astype(o_ref.dtype)

        return carry

    jax.lax.fori_loop(0, total, body, 0)


def attention(q, k_new, v_new, k_cache, v_cache, seq_lens):
    """q [B, QH, D] bf16 (rotated), k_new/v_new [B, KVH, D]; returns [B, QH, D] bf16."""
    batch, capacity, kv_heads, dim = k_cache.shape
    qh = q.shape[1]
    group = qh // kv_heads
    kvw = kv_heads * dim
    tk = _pick_tk(capacity)
    nbmax = capacity // tk
    gmax = batch * nbmax

    seq_lens = seq_lens.astype(jnp.int32)
    nb = jnp.maximum((seq_lens + tk - 1) // tk, 1)
    ends = jnp.cumsum(nb)
    starts = ends - nb
    total = ends[-1]
    g = jnp.arange(gmax, dtype=jnp.int32)
    blk_b = jnp.minimum(jnp.sum((ends[None, :] <= g[:, None]).astype(jnp.int32), axis=1), batch - 1).astype(jnp.int32)
    blk_j = jnp.clip(g - starts[blk_b], 0, nbmax - 1).astype(jnp.int32)
    meta = jnp.reshape(total, (1,)).astype(jnp.int32)

    # Block-diagonal query: row h*group+g holds q[h*group+g] in lanes of KV head h, zeros elsewhere.
    head_of_row = jnp.arange(qh) // group
    head_of_col = jnp.arange(kvw) // dim
    bd_mask = head_of_row[:, None] == head_of_col[None, :]
    qbd = jnp.where(bd_mask[None], jnp.tile(q, (1, 1, kv_heads)), jnp.zeros((), q.dtype))

    kc = k_cache.reshape(batch, capacity, kvw)
    vc = v_cache.reshape(batch, capacity, kvw)
    kn = k_new.reshape(batch, kvw)
    vn = v_new.reshape(batch, kvw)

    kernel = functools.partial(_attn_kernel, tk=tk, group=group, dim=dim, kv_heads=kv_heads,
                               scale=dim ** -0.5)
    full = lambda shape: pl.BlockSpec(shape, lambda i, *_: (0,) * len(shape))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4,
        grid=(1,),
        in_specs=[full((batch, qh, kvw)), full((batch, kvw)), full((batch, kvw)),
                  pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=full((batch, qh, dim)),
        scratch_shapes=[
            pltpu.VMEM((NBUF, tk, kvw), k_cache.dtype),
            pltpu.VMEM((NBUF, tk, kvw), v_cache.dtype),
            pltpu.SemaphoreType.DMA((2, NBUF)),
            pltpu.VMEM((qh, 1), F32),
            pltpu.VMEM((qh, 1), F32),
            pltpu.VMEM((qh, kvw), F32),
        ],
    )
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, qh, dim), q.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(seq_lens, blk_b, blk_j, meta, qbd, kn, vn, kc, vc)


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

    attn = attention(q, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
