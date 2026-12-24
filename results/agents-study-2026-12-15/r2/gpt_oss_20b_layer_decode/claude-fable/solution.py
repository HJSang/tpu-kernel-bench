"""gpt-oss full-attention decode layer for TPU v7x.

Attention over the KV cache is one Pallas kernel: a single streaming pass over K and V with an
online softmax, which only fetches the cache chunks below each request's seq_len (the chunk index map
is driven by scalar-prefetched tables, so unused chunks are never DMA'd).  The new token and the sink
logit are folded in afterwards in plain JAX.  Everything else follows the plain-JAX baseline.
"""
import math
import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-5
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG = -1e30
EXP_FLOOR = -80.0

Q_HEADS, KV_HEADS, HEAD_DIM = 64, 8, 64
PAIRS = 4            # two KV heads share one 128-lane column group of the [capacity, 512] cache
ROWS = 16            # query heads per pair of KV heads
LANES = 128


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (weight * y).astype(BF16)


def rope(x, positions):
    j = jnp.arange(32, dtype=F32)
    correction = lambda rotations: 64 * math.log(4096 / (rotations * 2 * math.pi)) / (2 * math.log(150000))
    low, high = max(correction(32), 0.0), min(correction(1), 63.0)
    ramp = jnp.clip((j - low) / (high - low), 0.0, 1.0)
    pos_freqs = 150000.0 ** (2 * j / 64)
    inv = (1.0 - ramp) / pos_freqs + ramp / (32.0 * pos_freqs)
    angle = positions.astype(F32)[:, None] * inv[None, :]
    factor = 1.0 + 0.1 * math.log(32.0)
    cos = (factor * jnp.cos(angle)).astype(BF16)[:, None, :]
    sin = (factor * jnp.sin(angle)).astype(BF16)[:, None, :]
    first, second = x[..., :32], x[..., 32:]
    return jnp.concatenate([first * cos - second * sin, second * cos + first * sin], axis=-1)


# ----------------------------------------------------------------------------------------------
# Pallas: streaming attention over the cache
# ----------------------------------------------------------------------------------------------

def _attn_kernel(chunk, sl_ref, tb_ref, tj_ref, qm_ref, k_ref, v_ref, acc_ref, m_ref, l_ref):
    b = pl.program_id(0)
    j = pl.program_id(1)
    n = sl_ref[b]
    c0 = j * chunk

    @pl.when(j == 0)
    def _init():
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)
        m_ref[...] = jnp.full(m_ref.shape, NEG, F32)
        l_ref[...] = jnp.zeros(l_ref.shape, F32)

    def step(masked):
        if masked:
            valid = (c0 + lax.broadcasted_iota(jnp.int32, (ROWS, chunk), 1)) < n
        for i in range(PAIRS):
            rows = slice(ROWS * i, ROWS * (i + 1))
            cols = slice(LANES * i, LANES * (i + 1))
            qi = qm_ref[0, rows, :]                      # [16, 128] bf16 (already scaled by 0.125)
            ki = k_ref[0, :, cols]                       # [chunk, 128] bf16
            s = lax.dot_general(qi, ki, (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)   # [16, chunk]
            s = s.astype(BF16).astype(F32)
            if masked:
                s = jnp.where(valid, s, NEG)
            m_old = m_ref[0, rows, 0:1]
            l_old = l_ref[0, rows, 0:1]
            m_new = jnp.maximum(m_old, jnp.max(s, axis=1, keepdims=True))
            alpha = jnp.exp(jnp.maximum(m_old - m_new, EXP_FLOOR))
            if masked:
                p = jnp.where(valid, jnp.exp(jnp.maximum(s - m_new, EXP_FLOOR)), 0.0)
            else:
                p = jnp.exp(s - m_new)
            l_new = l_old * alpha + jnp.sum(p, axis=1, keepdims=True)
            vi = v_ref[0, :, cols]                       # [chunk, 128] bf16
            pv = lax.dot_general(p.astype(BF16), vi, (((1,), (0,)), ((), ())),
                                 preferred_element_type=F32)  # [16, 128]
            acc_ref[0, rows, :] = acc_ref[0, rows, :] * alpha + pv
            m_ref[0, rows, :] = jnp.broadcast_to(m_new, (ROWS, LANES))
            l_ref[0, rows, :] = jnp.broadcast_to(l_new, (ROWS, LANES))

    @pl.when(c0 + chunk <= n)
    def _full():
        step(False)

    @pl.when(jnp.logical_and(c0 < n, c0 + chunk > n))
    def _partial():
        step(True)


def _cache_attention(q, seq_lens, k_cache, v_cache, chunk):
    """Online-softmax statistics of every query head over the visible cached positions.

    Returns acc [B,64,64] (sum of p * v, relative to the running max), m [B,64] (running max of the
    scaled bf16 scores, -1e30 for an empty cache) and l [B,64] (sum of p)."""
    batch, capacity = k_cache.shape[:2]
    nch = capacity // chunk
    kc = k_cache.reshape(batch, capacity, KV_HEADS * HEAD_DIM)
    vc = v_cache.reshape(batch, capacity, KV_HEADS * HEAD_DIM)

    # Query laid out against a pair of KV heads: head h uses lanes (h//8 % 2) * 64 .. + 64.
    q6 = q.reshape(batch, PAIRS, 2, 8, 1, HEAD_DIM)
    eye = jnp.eye(2, dtype=bool).reshape(1, 1, 2, 1, 2, 1)
    qm = jnp.where(eye, q6 * jnp.asarray(0.125, q.dtype), jnp.zeros((), q.dtype)).reshape(batch, Q_HEADS, LANES)

    # Block tables: a step whose chunk lies past seq_len maps to the next chunk that is needed (or the
    # last one fetched), so the pipeline issues no DMA for unused chunks.
    seq_lens = seq_lens.astype(jnp.int32)
    flat = jnp.arange(batch * nch, dtype=jnp.int32)
    active = (flat % nch) * chunk < seq_lens[flat // nch]
    big = batch * nch
    nxt = lax.cummin(jnp.where(active, flat, big), reverse=True)   # next chunk that will be used
    prev = lax.cummax(jnp.where(active, flat, 0))                   # or the last one that was
    idx = jnp.where(nxt < big, nxt, prev)
    tb = (idx // nch).astype(jnp.int32)
    tj = (idx % nch).astype(jnp.int32)

    def cache_map(b, j, sl, tb_, tj_):
        return tb_[b * nch + j], tj_[b * nch + j], 0

    def per_batch(b, j, sl, tb_, tj_):
        return b, 0, 0

    out_shape = jax.ShapeDtypeStruct((batch, Q_HEADS, LANES), F32)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    acc, m, l = pl.pallas_call(
        functools.partial(_attn_kernel, chunk),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(batch, nch),
            in_specs=[
                pl.BlockSpec((1, Q_HEADS, LANES), per_batch),
                pl.BlockSpec((1, chunk, KV_HEADS * HEAD_DIM), cache_map),
                pl.BlockSpec((1, chunk, KV_HEADS * HEAD_DIM), cache_map),
            ],
            out_specs=[
                pl.BlockSpec((1, Q_HEADS, LANES), per_batch),
                pl.BlockSpec((1, Q_HEADS, LANES), per_batch),
                pl.BlockSpec((1, Q_HEADS, LANES), per_batch),
            ],
        ),
        out_shape=[out_shape, out_shape, out_shape],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary")),
        **extra,
    )(seq_lens, tb, tj, qm, kc, vc)

    a6 = acc.reshape(batch, PAIRS, 2, 8, 2, HEAD_DIM)
    acc = jnp.stack([a6[:, :, 0, :, 0, :], a6[:, :, 1, :, 1, :]], axis=2).reshape(batch, Q_HEADS, HEAD_DIM)
    return acc, m[:, :, 0], l[:, :, 0]


def _attention(q, k, v, seq_lens, k_cache, v_cache, sinks, chunk):
    batch = q.shape[0]
    group = Q_HEADS // KV_HEADS
    acc, m, l = _cache_attention(q, seq_lens, k_cache, v_cache, chunk)
    qg = q.reshape(batch, KV_HEADS, group, HEAD_DIM)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32).astype(BF16)
    s_new = s_new.astype(F32).reshape(batch, Q_HEADS) * 0.125
    sink = jnp.broadcast_to(sinks.astype(F32)[None, :], (batch, Q_HEADS))
    top = jnp.maximum(jnp.maximum(m, s_new), sink)
    w_cache = jnp.exp(jnp.maximum(m - top, EXP_FLOOR))
    w_new = jnp.exp(s_new - top).astype(BF16).astype(F32)
    w_sink = jnp.exp(sink - top)
    denom = l * w_cache + w_new + w_sink
    v_heads = jnp.broadcast_to(v.astype(F32)[:, :, None, :], (batch, KV_HEADS, group, HEAD_DIM))
    v_heads = v_heads.reshape(batch, Q_HEADS, HEAD_DIM)
    attn = (acc * w_cache[:, :, None] + w_new[:, :, None] * v_heads) / denom[:, :, None]
    return attn.astype(BF16)


def _attention_xla(q, k, v, seq_lens, k_cache, v_cache, sinks):
    batch = q.shape[0]
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, head_dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(0.125, BF16)
    visible = jnp.concatenate([jnp.arange(k_cache.shape[1])[None, :] < seq_lens[:, None],
                               jnp.ones((batch, 1), bool)], axis=1)
    scores = jnp.where(visible[:, None, None, :], scores, -jnp.inf)
    scores = scores.reshape(batch, q_heads, -1)
    combined = jnp.concatenate(
        [scores, jnp.broadcast_to(sinks[None, :, None], scores.shape[:2] + (1,)).astype(scores.dtype)], axis=-1)
    combined = combined - jnp.max(combined, axis=-1, keepdims=True)
    probs = jax.nn.softmax(combined.astype(F32), axis=-1).astype(BF16)[..., :-1]
    probs = probs.reshape(batch, kv_heads, group, -1)
    return jnp.einsum("bkgc,bckd->bkgd", probs, values, preferred_element_type=F32).astype(BF16)


def _pick_chunk(capacity):
    if capacity % 1024 == 0:
        return 1024
    if capacity <= 1024 and capacity % 16 == 0:
        return capacity
    return None


def run(x, seq_lens, k_cache, v_cache, input_norm, post_attention_norm,
        wq, bq, wk, bk, wv, bv, sinks, wo, bo, router_weight, router_bias,
        w_gate_up, b_gate_up, w_down, b_down):
    batch, hidden = x.shape
    kv_heads, head_dim = k_cache.shape[-2:]
    q_heads = wq.shape[1] // head_dim
    a = rms(x, input_norm)
    q = (mm(a, wq) + bq).reshape(batch, q_heads, head_dim)
    k = (mm(a, wk) + bk).reshape(batch, kv_heads, head_dim)
    v = (mm(a, wv) + bv).reshape(batch, kv_heads, head_dim)
    q, k = rope(q, seq_lens), rope(k, seq_lens)

    chunk = _pick_chunk(k_cache.shape[1])
    if chunk is not None and (q_heads, kv_heads, head_dim) == (Q_HEADS, KV_HEADS, HEAD_DIM):
        attn = _attention(q, k, v, seq_lens, k_cache, v_cache, sinks, chunk)
    else:
        attn = _attention_xla(q, k, v, seq_lens, k_cache, v_cache, sinks)
    projected = mm(attn.reshape(batch, q_heads * head_dim), wo) + bo
    residual = x + projected
    z = rms(residual, post_attention_norm)

    logits = mm(z, router_weight) + router_bias
    selected, indices = lax.top_k(logits, 4)
    weights = jax.nn.softmax(selected.astype(F32), axis=-1).astype(BF16)
    moe = jnp.zeros_like(z)
    for expert in range(w_gate_up.shape[0]):
        route = jnp.sum(jnp.where(indices == expert, weights, 0.0), axis=1)
        gate_up = mm(z, w_gate_up[expert]) + b_gate_up[expert]
        gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
        gate = jnp.minimum(gate, 7.0)
        up = jnp.clip(up, -7.0, 7.0)
        gated = (up + 1.0) * gate * jax.nn.sigmoid(gate * 1.702)
        out = mm(gated, w_down[expert]) + b_down[expert]
        moe = moe + (out * route[:, None]).astype(BF16)
    return residual + moe, k, v
