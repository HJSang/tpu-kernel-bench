"""Llama-3.1-8B decoder layer, decode: XLA GEMVs + Pallas flash-decode attention.

The attention kernel streams only the valid part of each request's KV cache
(ceil(seq_len / blk) blocks) with a manual multi-buffered DMA pipeline that runs
across requests, instead of concatenating and attending over the whole cache.
"""
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return weight * normed.astype(BF16)


def inv_freq(dim):
    j = jnp.arange(0, dim, 2, dtype=F32)
    inv = 1.0 / (THETA ** (j / dim))
    wavelen = 2.0 * jnp.pi / inv
    scaled = jnp.where(wavelen > 8192.0, inv / 8.0, inv)
    smooth = (8192.0 / wavelen - 1.0) / 3.0
    smoothed = (1.0 - smooth) * scaled / 8.0 + smooth * scaled
    return jnp.where((wavelen >= 2048.0) & (wavelen <= 8192.0), smoothed, scaled)


def rope(x, positions):
    """x [B,T,H,D], positions [B,T]."""
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _round_scores(s, scale):
    s = s.astype(BF16).astype(F32) * scale
    return s.astype(BF16).astype(F32)


def _attn_kernel(lens_ref, q_ref, knr_ref, vnr_ref, kc_hbm, vc_hbm, o_ref,
                 kbuf, vbuf, sem, qbd_ref, m_ref, l_ref, acc_ref,
                 *, blk, ns, batch, kv_heads, group, dim, scale, interpret):
    qh = kv_heads * group
    width = kv_heads * dim

    def nblk(b):
        b = jnp.minimum(b, batch - 1)
        return jnp.maximum((lens_ref[b] + blk - 1) // blk, 1)

    def advance(b, j):
        last = j + 1 >= nblk(b)
        return jnp.where(last, b + 1, b), jnp.where(last, 0, j + 1)

    def copies(b, j, slot):
        ck = pltpu.make_async_copy(kc_hbm.at[b, pl.ds(j * blk, blk)], kbuf.at[slot], sem.at[0, slot])
        cv = pltpu.make_async_copy(vc_hbm.at[b, pl.ds(j * blk, blk)], vbuf.at[slot], sem.at[1, slot])
        return ck, cv

    def start(b, j, slot):
        ck, cv = copies(b, j, slot)
        ck.start()
        cv.start()

    total = lax.fori_loop(0, batch, lambda b, t: t + nblk(b), jnp.int32(0))

    # Prologue: put the first ns-1 blocks in flight.
    pb = jnp.int32(0)
    pj = jnp.int32(0)
    for s in range(ns - 1):
        @pl.when(s < total)
        def _(pb=pb, pj=pj, s=s):
            start(pb, pj, s)
        nb_, nj_ = advance(pb, pj)
        ok = s < total
        pb = jnp.where(ok, nb_, pb)
        pj = jnp.where(ok, nj_, pj)

    row_head = lax.broadcasted_iota(jnp.int32, (qh, width), 0) // group
    col_head = lax.broadcasted_iota(jnp.int32, (qh, width), 1) // dim
    diag = row_head == col_head

    def load_heads(buf, slot):
        if interpret:
            x = buf[slot]
            return jnp.concatenate([x[:, g, :] for g in range(kv_heads)], axis=1)
        # buf[slot] is [blk, kv_heads, dim] bf16; rows of the (8,128) tile are packed in
        # pairs into 32-bit words.  Unpack every head to [blk, dim] and lay heads along lanes.
        ref = buf.at[slot].reshape(blk * kv_heads, dim).bitcast(jnp.uint32)
        step = kv_heads // 2
        parts = []
        for p in range(step):
            w = ref[pl.ds(p, blk, stride=step), :]
            lo = pltpu.bitcast(w << 16, F32).astype(BF16)
            hi = pltpu.bitcast(w & jnp.uint32(0xFFFF0000), F32).astype(BF16)
            parts += [lo, hi]
        return jnp.concatenate(parts, axis=1)  # [blk, kv_heads*dim]

    def body(i, carry):
        b, j, pb, pj = carry
        slot = i % ns
        nxt = i + (ns - 1)

        @pl.when(nxt < total)
        def _():
            start(pb, pj, nxt % ns)

        nb_, nj_ = advance(pb, pj)
        ok = nxt < total
        pb = jnp.where(ok, nb_, pb)
        pj = jnp.where(ok, nj_, pj)

        seq_len = lens_ref[b]

        @pl.when(j == 0)
        def _():
            q = q_ref[b]  # [qh, dim] bf16
            qt = jnp.concatenate([q] * kv_heads, axis=1)
            qbd_ref[...] = jnp.where(diag, qt, jnp.zeros_like(qt))
            s_new = jnp.sum(q.astype(F32) * knr_ref[b], axis=1, keepdims=True)
            m_ref[...] = _round_scores(s_new, scale)
            l_ref[...] = jnp.ones_like(l_ref)
            vn = vnr_ref[b]
            acc_ref[...] = jnp.concatenate([vn] * kv_heads, axis=1)

        ck, cv = copies(0, 0, slot)
        ck.wait()
        k = load_heads(kbuf, slot)
        s = lax.dot_general(qbd_ref[...], k, (((1,), (1,)), ((), ())),
                            preferred_element_type=F32)  # [qh, blk]
        s = _round_scores(s, scale)
        pos = j * blk + lax.broadcasted_iota(jnp.int32, s.shape, 1)
        s = jnp.where(pos < seq_len, s, -jnp.inf)
        m_prev = m_ref[...]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
        m_ref[...] = m_new
        cv.wait()
        v = load_heads(vbuf, slot)
        acc_ref[...] = alpha * acc_ref[...] + jnp.dot(p.astype(BF16), v, preferred_element_type=F32)

        @pl.when(j == nblk(b) - 1)
        def _():
            acc = acc_ref[...]
            rh = lax.broadcasted_iota(jnp.int32, (qh, dim), 0) // group
            out = jnp.zeros((qh, dim), F32)
            for g in range(kv_heads):
                out = jnp.where(rh == g, acc[:, g * dim:(g + 1) * dim], out)
            o_ref[b] = (out / l_ref[...]).astype(o_ref.dtype)

        b2, j2 = advance(b, j)
        return b2, j2, pb, pj

    lax.fori_loop(0, total, body, (jnp.int32(0), jnp.int32(0), pb, pj))


def attention(q, k_new, v_new, k_cache, v_cache, seq_lens):
    """q [B,QH,D] bf16 (roped); k_new/v_new [B,KH,D] bf16; caches [B,C,KH,D]."""
    batch, capacity, kv_heads, dim = k_cache.shape
    qh = q.shape[1]
    group = qh // kv_heads
    if batch >= 32:
        blk = 256
    else:
        blk = 512
    blk = min(blk, capacity)
    while capacity % blk:
        blk //= 2
    ns = 3
    knr = jnp.repeat(k_new.astype(F32), group, axis=1)
    vnr = jnp.repeat(v_new.astype(F32), group, axis=1)
    kernel = functools.partial(_attn_kernel, blk=blk, ns=ns, batch=batch, kv_heads=kv_heads,
                               group=group, dim=dim, scale=float(dim) ** -0.5,
                               interpret=jax.default_backend() != "tpu")
    full = lambda shape: pl.BlockSpec(shape, lambda i, lens: (0,) * len(shape))
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[full(q.shape), full(knr.shape), full(vnr.shape),
                  pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
        out_specs=full((batch, qh, dim)),
        scratch_shapes=[
            pltpu.VMEM((ns, blk, kv_heads, dim), k_cache.dtype),
            pltpu.VMEM((ns, blk, kv_heads, dim), v_cache.dtype),
            pltpu.SemaphoreType.DMA((2, ns)),
            pltpu.VMEM((qh, kv_heads * dim), BF16),
            pltpu.VMEM((qh, 1), F32),
            pltpu.VMEM((qh, 1), F32),
            pltpu.VMEM((qh, kv_heads * dim), F32),
        ],
    )
    return pl.pallas_call(
        kernel,
        grid_spec=grid_spec,
        out_shape=jax.ShapeDtypeStruct((batch, qh, dim), BF16),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",),
                                             vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(seq_lens.astype(jnp.int32), q, knr, vnr, k_cache, v_cache)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    attn = attention(q, k, v, k_cache, v_cache, seq_lens)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
