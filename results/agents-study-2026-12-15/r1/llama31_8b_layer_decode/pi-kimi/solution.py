"""Llama-3.1 decoder layer with a ragged two-KV-head flash attention kernel."""
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
THETA = 500000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
BLOCK_C = 512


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
    angle = positions.astype(F32)[..., None] * inv_freq(x.shape[-1])[None, None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[:, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[:, :, None, :]
    half = x.shape[-1] // 2
    rotated = jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos).astype(BF16) + (rotated * sin).astype(BF16)


def _attention_kernel(lengths_ref, q_ref, k_ref, v_ref, new_k_ref, new_v_ref,
                      out_ref, k_buf, v_buf, k_sem, v_sem):
    b = pl.program_id(0)
    pair = pl.program_id(1)
    kv0 = pair * 2
    q = q_ref[...]
    nk = new_k_ref[...]
    nv = new_v_ref[...]
    length = lengths_ref[b]
    m = jnp.full((8,), -jnp.inf, F32)
    l = jnp.zeros((8,), F32)
    acc = jnp.zeros((8, 128), F32)
    rows = jax.lax.broadcasted_iota(jnp.int32, (8, 2 * BLOCK_C), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (8, 2 * BLOCK_C), 1)
    right_half = rows >= 4
    head_mask = jnp.where(right_half, cols >= BLOCK_C, cols < BLOCK_C)

    def update(state, scores, values, valid):
        m_old, l_old, acc_old = state
        scores = jnp.where(valid, scores, -jnp.inf)
        m_block = jnp.max(scores, axis=1)
        m_new = jnp.maximum(m_old, m_block)
        alpha = jnp.exp(m_old - m_new)
        p = jnp.exp(scores - m_new[:, None])
        p = jnp.where(valid, p, 0.0)
        l_new = alpha * l_old + p.sum(axis=1)
        av = jnp.dot(p.astype(BF16), values, preferred_element_type=F32)
        acc_new = alpha[:, None] * acc_old + av
        return m_new, l_new, acc_new

    def cache_body(i, state):
        start = i * BLOCK_C
        pltpu.make_async_copy(
            k_ref.at[b, pl.dslice(start, BLOCK_C), kv0, :],
            k_buf.at[pl.dslice(0, BLOCK_C), :], k_sem).start()
        pltpu.make_async_copy(
            k_ref.at[b, pl.dslice(start, BLOCK_C), kv0 + 1, :],
            k_buf.at[pl.dslice(BLOCK_C, BLOCK_C), :], k_sem).start()
        pltpu.make_async_copy(
            v_ref.at[b, pl.dslice(start, BLOCK_C), kv0, :],
            v_buf.at[pl.dslice(0, BLOCK_C), :], v_sem).start()
        pltpu.make_async_copy(
            v_ref.at[b, pl.dslice(start, BLOCK_C), kv0 + 1, :],
            v_buf.at[pl.dslice(BLOCK_C, BLOCK_C), :], v_sem).start()
        pltpu.make_async_copy(k_buf, k_buf, k_sem).wait()
        pltpu.make_async_copy(v_buf, v_buf, v_sem).wait()
        keys = k_buf[...]
        values = v_buf[...]
        scores = jnp.dot(q, keys.T, preferred_element_type=F32).astype(BF16)
        scores = (scores * BF16(128.0 ** -0.5)).astype(BF16)
        context_valid = (start + (cols % BLOCK_C)) < length
        return update(state, scores, values, head_mask & context_valid)

    blocks = (length + BLOCK_C - 1) // BLOCK_C
    state = jax.lax.fori_loop(0, jnp.maximum(blocks - 1, 0), cache_body,
                              (m, l, acc))
    # Fold the new token into the final cache tile.  Thus every sequence up to
    # BLOCK_C has exactly the oracle's single, final softmax normalization.
    start = jnp.maximum(blocks - 1, 0) * BLOCK_C
    pltpu.make_async_copy(
        k_ref.at[b, pl.dslice(start, BLOCK_C), kv0, :],
        k_buf.at[pl.dslice(0, BLOCK_C), :], k_sem).start()
    pltpu.make_async_copy(
        k_ref.at[b, pl.dslice(start, BLOCK_C), kv0 + 1, :],
        k_buf.at[pl.dslice(BLOCK_C, BLOCK_C), :], k_sem).start()
    pltpu.make_async_copy(
        v_ref.at[b, pl.dslice(start, BLOCK_C), kv0, :],
        v_buf.at[pl.dslice(0, BLOCK_C), :], v_sem).start()
    pltpu.make_async_copy(
        v_ref.at[b, pl.dslice(start, BLOCK_C), kv0 + 1, :],
        v_buf.at[pl.dslice(BLOCK_C, BLOCK_C), :], v_sem).start()
    pltpu.make_async_copy(k_buf, k_buf, k_sem).wait()
    pltpu.make_async_copy(v_buf, v_buf, v_sem).wait()
    keys = jnp.concatenate([k_buf[...], nk], axis=0)
    values = jnp.concatenate([v_buf[...], nv], axis=0)
    scores = jnp.dot(q, keys.T, preferred_element_type=F32).astype(BF16)
    scores = (scores * BF16(128.0 ** -0.5)).astype(BF16)
    nr = jax.lax.broadcasted_iota(jnp.int32, (8, 8), 0)
    nc = jax.lax.broadcasted_iota(jnp.int32, (8, 8), 1)
    new_valid = jnp.where(nr < 4, nc == kv0, nc == kv0 + 1)
    cache_valid = head_mask & ((start + (cols % BLOCK_C)) < length)
    valid = jnp.concatenate([cache_valid, new_valid], axis=1)
    m_old, l_old, acc_old = state
    scores = jnp.where(valid, scores, -jnp.inf)
    m_block = jnp.max(scores, axis=1)
    m_new = jnp.maximum(m_old, m_block)
    alpha = jnp.exp(m_old - m_new)
    p = jnp.where(valid, jnp.exp(scores - m_new[:, None]), 0.0)
    l_new = alpha * l_old + p.sum(axis=1)
    # The last tile (including the new token) uses the final denominator, so
    # one-tile sequences reproduce HF's normalized-bf16 probabilities exactly.
    p_norm = (p / l_new[:, None]).astype(BF16)
    av = jnp.dot(p_norm, values, preferred_element_type=F32)
    acc = alpha[:, None] * acc_old / l_new[:, None] + av
    out_ref[...] = acc.astype(BF16)


def attention(q, k_cache, v_cache, new_k, new_v, seq_lens):
    batch = q.shape[0]
    block = pl.BlockSpec
    q_spec = block((None, 8, 128), lambda b, p, *_: (b, p, 0))
    out_spec = block((None, 8, 128), lambda b, p, *_: (b, p, 0))
    new_spec = block((None, 8, 128), lambda b, p, *_: (b, 0, 0))
    kw = {}
    if jax.default_backend() != "tpu":
        kw["interpret"] = pltpu.InterpretParams()
    return pl.pallas_call(
        _attention_kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, 4),
            in_specs=[q_spec, block(memory_space=pl.ANY),
                      block(memory_space=pl.ANY), new_spec, new_spec],
            out_specs=out_spec,
            scratch_shapes=(pltpu.VMEM((2 * BLOCK_C, 128), BF16),
                            pltpu.VMEM((2 * BLOCK_C, 128), BF16),
                            pltpu.SemaphoreType.DMA(()),
                            pltpu.SemaphoreType.DMA(())),
        ),
        out_shape=jax.ShapeDtypeStruct(q.shape, BF16),
        **kw,
    )(seq_lens, q, k_cache, v_cache, new_k, new_v)


def attention_small(q, k_cache, v_cache, k, v, seq_lens):
    batch, capacity, kv_heads, dim = k_cache.shape
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, 4, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    return jnp.einsum("bkgc,bckd->bkgd", p, values,
                      preferred_element_type=F32).astype(BF16).reshape(batch, 32, dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)
    # The small-batch baseline is already essentially weight-bandwidth bound.
    # Ragged flash attention pays off for the large batch, where skipping
    # poison tails and cache concatenation removes hundreds of MB of traffic.
    if batch == 64:
        attn = attention(q, k_cache, v_cache, k, v, seq_lens)
    else:
        attn = attention_small(q, k_cache, v_cache, k, v, seq_lens)
    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
