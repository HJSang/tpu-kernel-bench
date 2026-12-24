"""Qwen3-4B decoder layer (decode step) for TPU v7x.

The dense parts (norms, projections, RoPE, MLP) stay on the XLA path of the baseline. Attention over the KV
cache is one Pallas kernel that streams K and V once, in their native [capacity*kv_heads, 128] row layout,
and only up to seq_lens[b] (blocks past the visible prefix are never fetched: their block index is clamped
to the last visible block, and the pipeline does not refetch an unchanged block). The softmax is the online
(running reference maximum) form; the new token is merged outside the kernel.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
THETA = 1000000.0
F32 = jnp.float32
BF16 = jnp.bfloat16
NEG = -1e30
BIG = 1 << 30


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


def _round_bf16(x):
    return x.astype(BF16).astype(F32)


def _attn_kernel(seq_ref, q_ref, k_ref, v_ref, mc_ref, cpos_ref, acc_ref, m_ref, l_ref, *,
                 cblk, sub, kvh, scale):
    """Grid (batch, cache block). Rows of k/v are (position, kv_head) pairs, 128 channels each.

    Query heads are taken 8 at a time (two kv heads). q @ k_rows^T gives [32, rows], where a column
    (position, kv) only matters for the 4 heads of that kv head. The 4 row groups are folded into one
    [8, rows] array (column class kv//2 picks the group; half of it is live), the softmax numerators are
    computed there, and unfolded again for the bf16 value matmul.
    """
    b = pl.program_id(0)
    j = pl.program_id(1)
    nrem = seq_ref[b] - j * cblk
    rs = sub * kvh
    groups = q_ref.shape[1] // 8

    @pl.when(j == 0)
    def _():
        acc_ref[...] = jnp.zeros(acc_ref.shape, F32)
        l_ref[...] = jnp.zeros(l_ref.shape, F32)
        m_ref[...] = jnp.full(m_ref.shape, NEG, F32)

    @pl.when(nrem > 0)
    def _():
        q = q_ref[0]
        trips = jnp.minimum((nrem + (sub - 1)) // sub, cblk // sub)

        def body(i, carry):
            m, l, acc = carry
            kc = k_ref[0, pl.ds(i * rs, rs), :]
            vc = v_ref[0, pl.ds(i * rs, rs), :]
            s_full = jax.lax.dot_general(q, kc, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            s8 = s_full[0:8, :] * mc_ref[0:8, :]
            for g in range(1, groups):
                s8 = s8 + s_full[8 * g:8 * g + 8, :] * mc_ref[8 * g:8 * g + 8, :]
            s8 = _round_bf16(_round_bf16(s8) * scale)
            valid = cpos_ref[...] < (nrem - i * sub)
            m_new = jnp.maximum(m, jnp.max(jnp.where(valid, s8, NEG), axis=1, keepdims=True))
            alpha = jnp.exp(m - m_new)
            p = jnp.where(valid, jnp.exp(s8 - m_new), 0.0)
            p_full = jnp.concatenate(
                [p * mc_ref[8 * g:8 * g + 8, :] for g in range(groups)], axis=0)
            alpha_full = jnp.concatenate([alpha] * groups, axis=0)
            l = l * alpha_full + jnp.sum(p_full, axis=1, keepdims=True)
            acc = acc * alpha_full + jax.lax.dot_general(
                p_full.astype(BF16), vc, (((1,), (0,)), ((), ())), preferred_element_type=F32)
            return m_new, l, acc

        m0 = m_ref[0, :, 0:1]
        l0 = l_ref[0, :, 0:1]
        acc0 = acc_ref[0]
        m, l, acc = jax.lax.fori_loop(0, trips, body, (m0, l0, acc0))
        acc_ref[0] = acc
        m_ref[0] = jnp.broadcast_to(m, m_ref.shape[1:])
        l_ref[0] = jnp.broadcast_to(l, l_ref.shape[1:])


def _cache_attention(q, seq_lens, k_cache, v_cache, cblk, sub):
    """Online-softmax partial sums over the visible cache: acc [B,H,D], m [B,8], l [B,H] (float32)."""
    batch, capacity, kvh, dim = k_cache.shape
    heads = q.shape[1]
    rows_blk = cblk * kvh
    rs = sub * kvh
    nblk = capacity // cblk
    k2 = k_cache.reshape(batch, capacity * kvh, dim)
    v2 = v_cache.reshape(batch, capacity * kvh, dim)

    col = np.arange(rs)
    kv_of_col = col % kvh
    row = np.arange(8)
    mc = np.concatenate(
        [np.broadcast_to((kv_of_col // 2 == g)[None, :], (8, rs)) for g in range(heads // 8)], axis=0
    ).astype(np.float32)
    live = (row[:, None] // 4) == (kv_of_col[None, :] % 2)
    cpos = np.where(live, (col // kvh)[None, :], BIG).astype(np.int32)

    def cache_map(b, j, seq):
        last = jnp.maximum((seq[b] + (cblk - 1)) // cblk - 1, 0)
        return b, jnp.minimum(j, last), 0

    kernel = functools.partial(_attn_kernel, cblk=cblk, sub=sub, kvh=kvh, scale=np.float32(dim ** -0.5))
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False
    acc, m, l = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, nblk),
            in_specs=[
                pl.BlockSpec((1, heads, dim), lambda b, j, seq: (b, 0, 0)),
                pl.BlockSpec((1, rows_blk, dim), cache_map),
                pl.BlockSpec((1, rows_blk, dim), cache_map),
                pl.BlockSpec((heads, rs), lambda b, j, seq: (0, 0)),
                pl.BlockSpec((8, rs), lambda b, j, seq: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, heads, dim), lambda b, j, seq: (b, 0, 0)),
                pl.BlockSpec((1, 8, dim), lambda b, j, seq: (b, 0, 0)),
                pl.BlockSpec((1, heads, dim), lambda b, j, seq: (b, 0, 0)),
            ],
        ),
        out_shape=[
            jax.ShapeDtypeStruct((batch, heads, dim), F32),
            jax.ShapeDtypeStruct((batch, 8, dim), F32),
            jax.ShapeDtypeStruct((batch, heads, dim), F32),
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary", "arbitrary"), vmem_limit_bytes=48 * 1024 * 1024),
        interpret=interpret,
    )(seq_lens.astype(jnp.int32), q, k2, v2, jnp.asarray(mc), jnp.asarray(cpos))
    return acc, m[:, :, 0], l[:, :, 0]


def _attention_xla(q, k, v, seq_lens, k_cache, v_cache, group):
    """Baseline attention path, for shapes the kernel does not cover."""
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
    return attn.reshape(batch, kv_heads * group, dim)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm, q_norm, k_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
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

    cblk = 1024 if capacity % 1024 == 0 else capacity
    sub = 128 if cblk % 128 == 0 else cblk
    use_kernel = (dim == 128 and kv_heads == 8 and group == 4 and capacity % 8 == 0
                  and cblk * kv_heads * dim * 2 <= 4 * 1024 * 1024)
    if use_kernel:
        acc, m8, l = _cache_attention(q, seq_lens, k_cache, v_cache, cblk, sub)
        m = jnp.tile(m8, (1, q_heads // 8))  # head h used the reference maximum of row h % 8
        k_h = jnp.repeat(k, group, axis=1).astype(F32)  # [B, H, D]
        v_h = jnp.repeat(v, group, axis=1).astype(F32)
        s_new = jnp.sum(q.astype(F32) * k_h, axis=-1)
        s_new = _round_bf16(_round_bf16(s_new) * np.float32(dim ** -0.5))
        m_f = jnp.maximum(m, s_new)
        alpha = jnp.exp(m - m_f)
        e_new = jnp.exp(s_new - m_f)
        l_f = l * alpha + e_new
        acc_f = acc * alpha[..., None] + _round_bf16(e_new)[..., None] * v_h
        attn = (acc_f / l_f[..., None]).astype(BF16)
    else:
        attn = _attention_xla(q, k, v, seq_lens, k_cache, v_cache, group)

    h = x + mm(attn.reshape(batch, q_heads * dim), wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
