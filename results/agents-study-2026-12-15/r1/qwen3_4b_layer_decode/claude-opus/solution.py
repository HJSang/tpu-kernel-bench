"""Qwen3-4B decoder layer decode: XLA projections/MLP + a Pallas ragged flash-decode attention kernel.

The attention kernel runs as one program that walks a flattened (batch, kv-block) work list built
from seq_lens, streaming only the valid KV blocks from HBM with a multi-slot manual DMA pipeline.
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


def _round_scale(s, scale):
    s = s.astype(BF16).astype(F32)
    return (s * scale).astype(BF16).astype(F32)


def _attn_kernel(seq_ref, bidx_ref, jidx_ref, tot_ref,
                 q_ref, kexp_ref, vexp_ref, hb_ref, k_hbm, v_hbm,
                 out_ref, kbuf, vbuf, sem, m_sc, l_sc, acc_sc,
                 *, tk, nbuf, kv_heads, scale):
    rows = tk * kv_heads
    total = tot_ref[0]

    def copies(i, slot):
        b = bidx_ref[i]
        start = pl.multiple_of(jidx_ref[i] * rows, rows)
        ck = pltpu.make_async_copy(k_hbm.at[b, pl.ds(start, rows)], kbuf.at[slot], sem.at[0, slot])
        cv = pltpu.make_async_copy(v_hbm.at[b, pl.ds(start, rows)], vbuf.at[slot], sem.at[1, slot])
        return ck, cv

    def start(i, slot):
        ck, cv = copies(i, slot)
        ck.start()
        cv.start()

    # Empty caches attend only to the new token: softmax weight 1 on v_new.
    out_ref[...] = vexp_ref[...]

    for s in range(nbuf - 1):
        @pl.when(s < total)
        def _():
            start(s, s)

    def body(i, carry):
        slot = i % nbuf
        nxt = i + (nbuf - 1)

        @pl.when(nxt < total)
        def _():
            start(nxt, nxt % nbuf)

        b = bidx_ref[i]
        j = jidx_ref[i]
        sl = seq_ref[b]

        @pl.when(j == 0)
        def _():
            q = q_ref[b].astype(F32)
            kn = kexp_ref[b].astype(F32)
            s0 = _round_scale(jnp.sum(q * kn, axis=-1, keepdims=True), scale)
            m_sc[...] = jnp.broadcast_to(s0, m_sc.shape)
            l_sc[...] = jnp.ones(l_sc.shape, F32)
            acc_sc[...] = vexp_ref[b].astype(F32)

        ck, cv = copies(i, slot)
        ck.wait()
        cv.wait()

        q = q_ref[b]
        k2 = kbuf[slot]
        s = jax.lax.dot_general(q, k2, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = _round_scale(s, scale)
        col = jax.lax.broadcasted_iota(jnp.int32, (1, rows), 1)
        valid = (sl - j * tk) * kv_heads
        s = jnp.where(col < valid, s + hb_ref[...], NEG)
        m_prev = m_sc[...][:, :1]
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l_sc[...][:, :1] + jnp.sum(p, axis=1, keepdims=True)
        pv = jnp.dot(p.astype(BF16), vbuf[slot], preferred_element_type=F32)
        acc = alpha * acc_sc[...] + pv
        acc_sc[...] = acc
        m_sc[...] = jnp.broadcast_to(m_new, m_sc.shape)
        l_sc[...] = jnp.broadcast_to(l_new, l_sc.shape)

        nb = (sl + tk - 1) // tk

        @pl.when(j == nb - 1)
        def _():
            out_ref[b] = (acc / l_new).astype(out_ref.dtype)

        return carry

    jax.lax.fori_loop(0, total, body, 0)


def attention(q, k_new, v_new, k_cache, v_cache, seq_lens):
    """q [B,H,D] bf16 (roped), k_new/v_new [B,KV,D]; returns [B,H,D] bf16."""
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    tk = min(256, capacity)
    while capacity % tk:
        tk //= 2
    nbuf = 5
    nblk = capacity // tk
    rows = tk * kv_heads
    scale = float(dim ** -0.5)

    seq_lens = seq_lens.astype(jnp.int32)
    nb = (seq_lens + tk - 1) // tk
    ends = jnp.cumsum(nb).astype(jnp.int32)
    starts = ends - nb
    total = ends[-1:].astype(jnp.int32)
    it = jnp.arange(batch * nblk, dtype=jnp.int32)
    bidx = jnp.clip(jnp.searchsorted(ends, it, side="right", method="compare_all"), 0, batch - 1).astype(jnp.int32)
    jidx = jnp.clip(it - starts[bidx], 0, nblk - 1).astype(jnp.int32)

    kexp = jnp.repeat(k_new, group, axis=1)
    vexp = jnp.repeat(v_new, group, axis=1)
    c = jnp.arange(rows, dtype=jnp.int32)[None, :]
    r = jnp.arange(q_heads, dtype=jnp.int32)[:, None]
    hb = jnp.where((c % kv_heads) == (r // group), 0.0, NEG).astype(F32)

    k2 = k_cache.reshape(batch, capacity * kv_heads, dim)
    v2 = v_cache.reshape(batch, capacity * kv_heads, dim)

    full3 = lambda i, *_: (0, 0, 0)
    kernel = functools.partial(_attn_kernel, tk=tk, nbuf=nbuf, kv_heads=kv_heads, scale=scale)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, dim), BF16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(1,),
            in_specs=[
                pl.BlockSpec((batch, q_heads, dim), full3),
                pl.BlockSpec((batch, q_heads, dim), full3),
                pl.BlockSpec((batch, q_heads, dim), full3),
                pl.BlockSpec((q_heads, rows), lambda i, *_: (0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec((batch, q_heads, dim), full3),
            scratch_shapes=[
                pltpu.VMEM((nbuf, rows, dim), BF16),
                pltpu.VMEM((nbuf, rows, dim), BF16),
                pltpu.SemaphoreType.DMA((2, nbuf)),
                pltpu.VMEM((q_heads, 128), F32),
                pltpu.VMEM((q_heads, 128), F32),
                pltpu.VMEM((q_heads, dim), F32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(seq_lens, bidx, jidx, total, q, kexp, vexp, hb, k2, v2)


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
