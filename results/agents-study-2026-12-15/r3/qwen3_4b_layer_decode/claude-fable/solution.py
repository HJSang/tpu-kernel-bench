"""Qwen3-4B decoder layer (decode): XLA projections/MLP + a Pallas KV-cache attention kernel.

The cache attention is the only part the plain-JAX baseline does badly (it concatenates and
re-lays-out the whole KV cache, masked slots included).  Here a Pallas kernel streams only the
visible cache prefix of each request (manual double-buffered DMA, chunked), with K and V viewed as
[capacity, kv_heads*head_dim] so every MXU product has a dense, lane-major result.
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
NEG = -1e30
CHUNK = 1024  # cache slots per DMA chunk
TRANS_B = (((1,), (1,)), ((), ()))
PLAIN = (((1,), (0,)), ((), ()))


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


# ----------------------------------------------------------------------------------------------
# Baseline attention (used for shapes the kernel does not cover).
# ----------------------------------------------------------------------------------------------
def _attn_xla(q, k, v, seq_lens, k_cache, v_cache, group):
    batch, capacity, kv_heads, dim = k_cache.shape
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.reshape(batch, kv_heads * group * dim)


# ----------------------------------------------------------------------------------------------
# Pallas cache attention.
#   Two KV heads ("a pair") are handled per MXU product: the 8 query heads of pair t form an
#   [8, 256] block-diagonal lhs, the keys/values are the [chunk, 256] lane slice of the chunk.
# ----------------------------------------------------------------------------------------------
def _wide(x, reps):
    # [8, 128] -> [8, 128 * reps] (lane-tile repetition).
    if reps == 1:
        return x
    return jnp.concatenate([x] * reps, axis=1)


def _attn_kernel(seq_ref, qp_ref, sn_ref, k_hbm, v_hbm, acc_ref, pn_ref,
                 kbuf, vbuf, ksem, vsem, sc_ref, m_ref, l_ref, *, chunk, scale, pairs, width):
    b = pl.program_id(0)
    n = seq_ref[b]
    nch = (n + (chunk - 1)) // chunk
    reps = chunk // 128

    def kcopy(i, slot):
        return pltpu.make_async_copy(k_hbm.at[b, pl.ds(i * chunk, chunk)], kbuf.at[slot], ksem.at[slot])

    def vcopy(i, slot):
        return pltpu.make_async_copy(v_hbm.at[b, pl.ds(i * chunk, chunk)], vbuf.at[slot], vsem.at[slot])

    @pl.when(nch > 0)
    def _():
        kcopy(0, 0).start()

    # Running max starts at the new token's score (always visible).
    for t in range(pairs):
        m_ref[t] = sn_ref[0, t]
        acc_ref[0, t] = jnp.zeros((8, width), F32)

    # ---- pass 1: scores of the visible cache prefix, running max --------------------------
    def k_body(i, carry):
        slot = lax.rem(i, 2)
        kcopy(i, slot).wait()

        @pl.when(i + 1 < nch)
        def _():
            kcopy(i + 1, 1 - slot).start()

        col = lax.broadcasted_iota(jnp.int32, (8, chunk), 1) + i * chunk
        valid = col < n
        for t in range(pairs):
            kt = kbuf[slot, :, t * width:(t + 1) * width]  # [chunk, 256] bf16
            s = lax.dot_general(qp_ref[0, t], kt, TRANS_B, preferred_element_type=F32)  # [8, chunk]
            s = s.astype(BF16).astype(F32) * scale
            s = s.astype(BF16).astype(F32)
            s = jnp.where(valid, s, NEG)
            sc_ref[i, t] = s
            m_ref[t] = jnp.maximum(m_ref[t], jnp.max(s, axis=1, keepdims=True))
        return carry

    lax.fori_loop(0, nch, k_body, 0)

    @pl.when(nch > 0)
    def _():
        vcopy(0, 0).start()

    # ---- pass 2: exp and denominators ------------------------------------------------------
    for t in range(pairs):
        l_ref[t] = jnp.exp(sn_ref[0, t] - m_ref[t])

    def e_body(i, carry):
        for t in range(pairs):
            e = jnp.exp(sc_ref[i, t] - _wide(m_ref[t], reps))
            sc_ref[i, t] = e
            l_ref[t] = l_ref[t] + jnp.sum(e, axis=1, keepdims=True)
        return carry

    lax.fori_loop(0, nch, e_body, 0)

    for t in range(pairs):
        inv = 1.0 / l_ref[t]
        pn_ref[0, t] = jnp.exp(sn_ref[0, t] - m_ref[t]) * inv
        l_ref[t] = inv

    # ---- pass 3: p @ V over the visible cache prefix ---------------------------------------
    def v_body(i, carry):
        slot = lax.rem(i, 2)
        vcopy(i, slot).wait()

        @pl.when(i + 1 < nch)
        def _():
            vcopy(i + 1, 1 - slot).start()

        for t in range(pairs):
            p = (sc_ref[i, t] * _wide(l_ref[t], reps)).astype(BF16)  # [8, chunk]
            vt = vbuf[slot, :, t * width:(t + 1) * width]  # [chunk, 256] bf16
            acc_ref[0, t] = acc_ref[0, t] + lax.dot_general(p, vt, PLAIN, preferred_element_type=F32)
        return carry

    lax.fori_loop(0, nch, v_body, 0)


def _attn_pallas(q, k, v, seq_lens, k_cache, v_cache, group, chunk):
    batch, capacity, kv_heads, dim = k_cache.shape
    pairs = kv_heads // 2
    width = 2 * dim
    scale = dim ** -0.5
    qg = q.reshape(batch, kv_heads, group, dim)

    # New-token score (same rounding points as the cache scores).
    sn = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32)
    sn = (sn.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
    sn = jnp.broadcast_to(sn.reshape(batch, pairs, 2 * group, 1), (batch, pairs, 2 * group, 128))

    # Block-diagonal query pairs: rows 0..3 -> even KV head (lanes 0..127), rows 4..7 -> odd one.
    q5 = qg.reshape(batch, pairs, 2, group, dim)
    z = jnp.zeros((batch, pairs, group, dim), BF16)
    qp = jnp.concatenate([
        jnp.concatenate([q5[:, :, 0], z], axis=-1),
        jnp.concatenate([z, q5[:, :, 1]], axis=-1)], axis=2)  # [B, pairs, 8, 256]

    k3 = k_cache.reshape(batch, capacity, kv_heads * dim)
    v3 = v_cache.reshape(batch, capacity, kv_heads * dim)
    nmax = capacity // chunk

    kernel = functools.partial(_attn_kernel, chunk=chunk, scale=scale, pairs=pairs, width=width)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    acc, pn = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch,),
            in_specs=[
                pl.BlockSpec((1, pairs, 2 * group, width), lambda b, s: (b, 0, 0, 0)),
                pl.BlockSpec((1, pairs, 2 * group, 128), lambda b, s: (b, 0, 0, 0)),
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=[
                pl.BlockSpec((1, pairs, 2 * group, width), lambda b, s: (b, 0, 0, 0)),
                pl.BlockSpec((1, pairs, 2 * group, 128), lambda b, s: (b, 0, 0, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((2, chunk, kv_heads * dim), BF16),
                pltpu.VMEM((2, chunk, kv_heads * dim), BF16),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM((nmax, pairs, 2 * group, chunk), F32),
                pltpu.VMEM((pairs, 2 * group, 128), F32),
                pltpu.VMEM((pairs, 2 * group, 128), F32),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((batch, pairs, 2 * group, width), F32),
            jax.ShapeDtypeStruct((batch, pairs, 2 * group, 128), F32),
        ],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="qwen3_decode_cache_attention",
        **extra,
    )(seq_lens.astype(jnp.int32), qp, sn, k3, v3)

    # Diagonal blocks of the pair products -> [B, kv_heads, group, dim].
    cache_part = jnp.stack([acc[:, :, :group, :dim], acc[:, :, group:, dim:]], axis=2)
    cache_part = cache_part.reshape(batch, kv_heads, group, dim)
    p_new = pn[..., 0].reshape(batch, kv_heads, group).astype(BF16).astype(F32)
    attn = cache_part + p_new[..., None] * v.astype(F32)[:, :, None, :]
    return attn.astype(BF16).reshape(batch, kv_heads * group * dim)


def _use_kernel(capacity, kv_heads, group, dim):
    return (capacity % CHUNK == 0 and capacity >= CHUNK and dim == 128
            and group == 4 and kv_heads % 2 == 0)


def _layer(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
           wq, wk, wv, wo, w_gate, w_up, w_down, chunk):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    group = q_heads // kv_heads
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = mm(a, wq).reshape(batch, 1, q_heads, dim)
    k = mm(a, wk).reshape(batch, 1, kv_heads, dim)
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    q = rope(rms_norm(q, q_norm), positions)[:, 0]
    k = rope(rms_norm(k, k_norm), positions)[:, 0]

    if chunk is None:
        attn = _attn_xla(q, k, v, seq_lens, k_cache, v_cache, group)
    else:
        attn = _attn_pallas(q, k, v, seq_lens, k_cache, v_cache, group, chunk)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    group = (wq.shape[1] // dim) // kv_heads
    chunk = CHUNK if _use_kernel(capacity, kv_heads, group, dim) else None
    return _layer(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
                  wq, wk, wv, wo, w_gate, w_up, w_down, chunk)
