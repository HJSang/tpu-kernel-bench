"""Llama-3.1-8B decoder layer, decode: XLA weight matmuls + ragged Pallas KV-cache attention.

The baseline concatenates the new token onto both caches (full copies) and attends over every slot.
Here the caches are streamed once each, in place, by two Pallas kernels whose block index is frozen
past seq_lens[b] (scalar prefetch), so masked slots are neither fetched nor multiplied. The new token
is handled separately in XLA. Rounding points follow the HF contract.
"""
import functools

import jax
import jax.numpy as jnp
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


# ----------------------------------------------------------------------------------------------
# Baseline attention (kept where the Pallas path is not expected to win).
# ----------------------------------------------------------------------------------------------
def _attention_xla(q, k, v, seq_lens, k_cache, v_cache):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    keys = jnp.concatenate([k_cache, k[:, None]], axis=1)
    values = jnp.concatenate([v_cache, v[:, None]], axis=1)
    qg = q.reshape(batch, kv_heads, group, dim)
    scores = jnp.einsum("bkgd,bckd->bkgc", qg, keys, preferred_element_type=F32)
    scores = (scores.astype(BF16) * dim ** -0.5).astype(BF16)
    visible = jnp.arange(capacity)[None, :] < seq_lens[:, None]
    mask = jnp.concatenate([visible, jnp.ones((batch, 1), bool)], axis=1)[:, None, None, :]
    p = jax.nn.softmax(jnp.where(mask, scores, -jnp.inf).astype(F32), axis=-1).astype(BF16)
    attn = jnp.einsum("bkgc,bckd->bkgd", p, values, preferred_element_type=F32).astype(BF16)
    return attn.reshape(batch, q_heads * dim)


# ----------------------------------------------------------------------------------------------
# Pallas attention over the cache.
#
# KV heads are processed in quads so every matmul operand is (16, 128)-aligned: 16 query heads
# (4 KV heads x group 4) against a [rows, 4*128] slab of the cache. The query slab is block-diagonal
# (a query head is zero outside its own KV head's 128 columns), so the zero products add exactly 0.
# ----------------------------------------------------------------------------------------------
QUAD = 4


def _scores_kernel(seq_ref, q_ref, k_ref, o_ref, *, rows, nquad, qrows, width):
    b = pl.program_id(0)
    j = pl.program_id(1)

    @pl.when(j * rows < seq_ref[b])
    def _():
        for i in range(nquad):
            qb = q_ref[i * qrows:(i + 1) * qrows, :]  # [qrows, width] bf16
            kb = k_ref[:, i * width:(i + 1) * width]  # [rows, width] bf16
            o_ref[i * qrows:(i + 1) * qrows, :] = jax.lax.dot_general(
                qb, kb, (((1,), (1,)), ((), ())), preferred_element_type=F32)  # [qrows, rows]


def _values_kernel(seq_ref, p_ref, v_ref, o_ref, *, rows, nquad, qrows, width):
    b = pl.program_id(0)
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _():
        o_ref[...] = jnp.zeros(o_ref.shape, F32)

    @pl.when(j * rows < seq_ref[b])
    def _():
        for i in range(nquad):
            pb = p_ref[i * qrows:(i + 1) * qrows, :]  # [qrows, rows] bf16
            vb = v_ref[:, i * width:(i + 1) * width]  # [rows, width] bf16
            o_ref[i * qrows:(i + 1) * qrows, :] += jnp.dot(pb, vb, preferred_element_type=F32)


def _attention_pallas(q, k, v, seq_lens, k_cache, v_cache, rows=1024):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = q.shape[1]
    group = q_heads // kv_heads
    kv_dim = kv_heads * dim
    nquad = kv_heads // QUAD
    qrows = QUAD * group
    width = QUAD * dim
    nblk = capacity // rows
    interpret = pltpu.InterpretParams() if jax.default_backend() != "tpu" else False

    seq_lens = seq_lens.astype(jnp.int32)
    qg = q.reshape(batch, kv_heads, group, dim)
    kc = k_cache.reshape(batch, capacity, kv_dim)
    vc = v_cache.reshape(batch, capacity, kv_dim)

    # Block-diagonal query slab: row 4*h+g holds q[h, g] in columns (h % QUAD)*dim .. +dim.
    local = jnp.arange(kv_heads, dtype=jnp.int32) % QUAD
    diag = (local[:, None] == jnp.arange(QUAD, dtype=jnp.int32)[None, :])[None, :, None, :, None]
    qq = jnp.where(diag, qg[:, :, :, None, :], jnp.zeros((), BF16)).reshape(batch, q_heads, width)

    def last_block(b, j, seq):
        # Freeze the block index past the valid prefix: an unchanged index is not re-fetched.
        nvalid = (seq[b] + (rows - 1)) // rows
        return jnp.minimum(j, jnp.maximum(nvalid - 1, 0))

    cache_spec = pl.BlockSpec((None, rows, kv_dim), lambda b, j, seq: (b, last_block(b, j, seq), 0))
    slot_spec = pl.BlockSpec((None, q_heads, rows), lambda b, j, seq: (b, 0, last_block(b, j, seq)))
    head_spec = pl.BlockSpec((None, q_heads, width), lambda b, j, seq: (b, 0, 0))
    params = pltpu.CompilerParams(dimension_semantics=("arbitrary", "arbitrary"))
    kw = dict(rows=rows, nquad=nquad, qrows=qrows, width=width)

    scores = pl.pallas_call(
        functools.partial(_scores_kernel, **kw),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(batch, nblk),
            in_specs=[head_spec, cache_spec], out_specs=slot_spec),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, capacity), F32),
        compiler_params=params, interpret=interpret,
    )(seq_lens, qq, kc)  # [B, 32, C]; slots in skipped blocks are unwritten and masked below

    scale = dim ** -0.5
    visible = (jnp.arange(capacity, dtype=jnp.int32)[None, :] < seq_lens[:, None])[:, None, :]
    sc = (scores.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
    sc = jnp.where(visible, sc, -jnp.inf)
    s_new = jnp.einsum("bkgd,bkd->bkg", qg, k, preferred_element_type=F32).reshape(batch, q_heads)
    s_new = (s_new.astype(BF16).astype(F32) * scale).astype(BF16).astype(F32)
    m = jnp.maximum(jnp.max(sc, axis=-1), s_new)
    e = jnp.exp(sc - m[..., None])
    e_new = jnp.exp(s_new - m)
    inv = 1.0 / (jnp.sum(e, axis=-1) + e_new)
    p = (e * inv[..., None]).astype(BF16)  # exactly 0 on masked slots
    p_new = (e_new * inv).astype(BF16)

    acc = pl.pallas_call(
        functools.partial(_values_kernel, **kw),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(batch, nblk),
            in_specs=[slot_spec, cache_spec], out_specs=head_spec),
        out_shape=jax.ShapeDtypeStruct((batch, q_heads, width), F32),
        compiler_params=params, interpret=interpret,
    )(seq_lens, p, vc)  # [B, 32, 4*128]

    acc = acc.reshape(batch, kv_heads, group, QUAD, dim)
    acc = jnp.stack([acc[:, h, :, h % QUAD, :] for h in range(kv_heads)], axis=1)  # [B, 8, 4, 128]
    attn = acc + p_new.reshape(batch, kv_heads, group, 1).astype(F32) * v.astype(F32)[:, :, None, :]
    return attn.astype(BF16).reshape(batch, q_heads * dim)


def _use_pallas(batch, capacity, kv_heads, dim, group):
    # Batch 1 is dominated by the weight stream, which XLA already runs at HBM bandwidth, so it keeps
    # the baseline path; so do shapes the (16, 128)-aligned kernels are not laid out for.
    return (batch > 1 and capacity % 1024 == 0 and kv_heads % QUAD == 0 and dim % 128 == 0
            and (QUAD * group) % 16 == 0)


def run(x, seq_lens, k_cache, v_cache, attn_norm, ffn_norm,
        wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, capacity, kv_heads, dim = k_cache.shape
    q_heads = wq.shape[1] // dim
    positions = seq_lens[:, None]
    a = rms_norm(x, attn_norm)
    q = rope(mm(a, wq).reshape(batch, 1, q_heads, dim), positions)[:, 0]
    k = rope(mm(a, wk).reshape(batch, 1, kv_heads, dim), positions)[:, 0]
    v = mm(a, wv).reshape(batch, kv_heads, dim)

    if _use_pallas(batch, capacity, kv_heads, dim, q_heads // kv_heads):
        attn = _attention_pallas(q, k, v, seq_lens, k_cache, v_cache)
    else:
        attn = _attention_xla(q, k, v, seq_lens, k_cache, v_cache)

    h = x + mm(attn, wo)
    f = rms_norm(h, ffn_norm)
    mlp = mm(jax.nn.silu(mm(f, w_gate)) * mm(f, w_up), w_down)
    return h + mlp, k, v
