"""Llama-3.1-8B decoder layer, decode step, for TPU v7x.

Dense projections and the MLP stay in XLA (weight streaming is already HBM-bound there). For
batched workloads the cache attention is one Pallas kernel that reads the KV cache in its native
[batch, capacity, 8, 128] layout exactly once, skips cache blocks beyond `seq_lens[b]` (no DMA, no
compute), and runs a streaming softmax. Batch 1 (and shapes the kernel is not written for) keep the
plain XLA path.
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
NEG = -1e30
BLOCK = 1024  # cache slots per kernel step


def mm(x, w):
    return jnp.dot(x.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms_norm(x, weight):
    xf = x.astype(F32)
    normed = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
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


def _attention_xla(q, k, v, seq_lens, k_cache, v_cache):
    """The baseline's attention, unchanged."""
    batch, capacity, kv_heads, dim = k_cache.shape
    group = q.shape[1] // kv_heads
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.reshape(batch, -1)


def _attn_kernel(nb_ref, sl_ref, q_ref, m0_ref, a0_ref, k_ref, v_ref, o_ref,
                 m_ref, l_ref, acc_ref, *, cb, nblk, scale, on_tpu):
    """One grid step = one block of `cb` cache slots of request b.

    q_ref [1,32,128] bf16; m0_ref/a0_ref [1,32,128] f32 (new-token score / value);
    k_ref, v_ref [1,cb,8,128] bf16 in the cache's own layout; o_ref [1,32,128] bf16.
    State across the steps of one request: running max m, sum l, weighted values acc.
    """
    b = pl.program_id(0)
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _init():
        m_ref[...] = m0_ref[0]
        l_ref[...] = jnp.ones(l_ref.shape, F32)
        acc_ref[...] = a0_ref[0]

    @pl.when(j < nb_ref[b])
    def _block():
        n_valid = sl_ref[b] - j * cb
        valid = lax.broadcasted_iota(jnp.int32, (8, cb), 1) < n_valid
        lo_s = lax.broadcasted_iota(jnp.int32, (8, cb), 0) < 4
        lo_o = lax.broadcasted_iota(jnp.int32, (8, 128), 0) < 4
        # bf16 rows (slot, head) pack in pairs into uint32 rows (slot, head pair); a strided load of
        # every 4th uint32 row gathers one head pair over all slots of the block.
        if on_tpu:
            ku = k_ref.reshape(cb * 8, 128).bitcast(jnp.uint32)
            vu = v_ref.reshape(cb * 8, 128).bitcast(jnp.uint32)
        else:  # the CPU interpreter has no ref reshape/bitcast: same packing, on loaded values
            ku = pltpu.bitcast(k_ref[0].reshape(cb * 8, 128), jnp.uint32)
            vu = pltpu.bitcast(v_ref[0].reshape(cb * 8, 128), jnp.uint32)

        def unpack(u):
            even = pltpu.bitcast(u << 16, F32).astype(BF16)
            odd = pltpu.bitcast(u & jnp.uint32(0xFFFF0000), F32).astype(BF16)
            return even, odd

        for pair in range(4):
            rows = slice(8 * pair, 8 * pair + 8)
            q = q_ref[0, rows, :]                      # [8,128]: 4 heads on kv 2p, 4 on kv 2p+1
            k_even, k_odd = unpack(ku[pair::4, :])     # [cb,128] each
            v_even, v_odd = unpack(vu[pair::4, :])
            s_even = jnp.einsum("nd,md->nm", q, k_even, preferred_element_type=F32)
            s_odd = jnp.einsum("nd,md->nm", q, k_odd, preferred_element_type=F32)
            s = jnp.where(lo_s, s_even, s_odd)         # [8,cb]
            s = (s.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
            s = jnp.where(valid, s, NEG)
            m_cur = jnp.max(s, axis=1, keepdims=True)  # [8,1]
            p = jnp.exp(s - m_cur)                     # [8,cb], zero on masked slots
            p16 = p.astype(BF16)
            pv_even = jnp.dot(p16, v_even, preferred_element_type=F32)
            pv_odd = jnp.dot(p16, v_odd, preferred_element_type=F32)
            pv = jnp.where(lo_o, pv_even, pv_odd)      # [8,128]
            m_cur = jnp.broadcast_to(m_cur, (8, 128))
            l_cur = jnp.broadcast_to(jnp.sum(p, axis=1, keepdims=True), (8, 128))
            m_prev = m_ref[rows, :]
            m_next = jnp.maximum(m_prev, m_cur)
            alpha = jnp.exp(m_prev - m_next)
            beta = jnp.exp(m_cur - m_next)
            m_ref[rows, :] = m_next
            l_ref[rows, :] = alpha * l_ref[rows, :] + beta * l_cur
            acc_ref[rows, :] = alpha * acc_ref[rows, :] + beta * pv

    @pl.when(j == nblk - 1)
    def _finish():
        o_ref[0] = (acc_ref[...] / l_ref[...]).astype(BF16)


def _attention_pallas(q, k, v, seq_lens, k_cache, v_cache):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    cb = BLOCK
    nblk = capacity // cb
    scale = dim ** -0.5

    seq_lens = seq_lens.astype(jnp.int32)
    nblocks = (seq_lens + (cb - 1)) // cb  # cache blocks request b really needs

    # The new token: its score seeds the running max, its value the accumulator (weight exp(0)=1).
    k_rep = jnp.repeat(k, group, axis=1)
    s_new = jnp.einsum("bhd,bhd->bh", q, k_rep, preferred_element_type=F32)
    s_new = (s_new.astype(BF16) * scale).astype(BF16).astype(F32)
    m0 = jnp.broadcast_to(s_new[:, :, None], (batch, q_heads, dim))
    a0 = jnp.repeat(v, group, axis=1).astype(F32)

    def cache_index(b, j, nb_ref, sl_ref):
        # Steps beyond the needed blocks repeat the last needed block: no new DMA is issued.
        return b, jnp.minimum(j, jnp.maximum(nb_ref[b] - 1, 0)), 0, 0

    def per_request(b, j, nb_ref, sl_ref):
        return b, 0, 0

    small = pl.BlockSpec((1, q_heads, dim), per_request)
    cache = pl.BlockSpec((1, cb, kv_heads, dim), cache_index)
    state = pltpu.VMEM((q_heads, dim), F32)
    on_tpu = jax.default_backend() == "tpu"
    interpret = False if on_tpu else pltpu.InterpretParams()
    attn = pl.pallas_call(
        functools.partial(_attn_kernel, cb=cb, nblk=nblk, scale=scale, on_tpu=on_tpu),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(batch, nblk),
            in_specs=[small, small, small, cache, cache],
            out_specs=small,
            scratch_shapes=[state, state, state],
        ),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, dim), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024,
        ),
        interpret=interpret,
        name="llama_decode_attention",
    )(nblocks, seq_lens, q, m0, a0, k_cache, v_cache)
    return attn.reshape(batch, q_heads * dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    use_kernel = (batch >= 2 and capacity % BLOCK == 0 and kv_heads == 8 and dim == 128
                  and q_heads == 32 and k_cache.dtype == BF16 and v_cache.dtype == BF16)
    if use_kernel:
        attn = _attention_pallas(q, k, v, seq_lens, k_cache, v_cache)
    else:
        attn = _attention_xla(q, k, v, seq_lens, k_cache, v_cache)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
