"""Gemma-3 sliding layer: XLA matmuls + a Pallas sliding-window GQA attention kernel.

The attention kernel works directly on the [tokens, heads*128] projection layouts (no transposes):
one grid step = one KV head (two query heads) x one block of BQ queries; the whole K/V column of
that KV head sits in VMEM and the kernel slices the (WINDOW/BQ + 1)*BQ keys the block can see, so
only ~1.25x the necessary score work is done instead of the full causal square.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = 168 ** -0.5
BQ = 256


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope_tokens_major(x):
    # x: [batch, tokens, heads, dim]
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[1], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[None, :, None, :]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def _attn_kernel(q_ref, k_ref, v_ref, o_ref, *, bq, nb, head_dim, group):
    i = pl.program_id(2)
    slab = (nb + 1) * bq
    row = jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 0)
    col = jax.lax.broadcasted_iota(jnp.int32, (bq, bq), 1)
    tri = col <= row  # diag block: allowed; edge block: masked
    neg = jnp.float32(-jnp.inf)

    def body(first):
        if first:
            start = 0
        else:
            start = pl.multiple_of((i - nb) * bq, bq)
        k = k_ref[pl.ds(start, slab), :]
        v = v_ref[pl.ds(start, slab), :]
        if first:
            qpos = i * bq + jax.lax.broadcasted_iota(jnp.int32, (bq, slab), 0)
            kpos = jax.lax.broadcasted_iota(jnp.int32, (bq, slab), 1)
            allowed = kpos <= qpos  # window edge never reached for the first nb blocks
        def scores(q, kk):
            s = jax.lax.dot_general(q, kk, (((1,), (1,)), ((), ())), preferred_element_type=F32)
            return (s.astype(BF16).astype(F32) * SCALE).astype(BF16).astype(F32)

        outs = []
        for h in range(group):
            q = q_ref[:, h * head_dim:(h + 1) * head_dim]
            if first:
                s = jnp.where(allowed, scores(q, k), neg)
                m = jnp.max(s, axis=1, keepdims=True)
                e = jnp.exp(s - m)
                l = jnp.sum(e, axis=1, keepdims=True)
                o = jnp.dot(e.astype(BF16), v, preferred_element_type=F32)
            else:
                se = jnp.where(tri, neg, scores(q, k[:bq]))
                sm = scores(q, k[bq:nb * bq])
                sd = jnp.where(tri, scores(q, k[nb * bq:]), neg)
                m = jnp.maximum(jnp.maximum(jnp.max(se, axis=1, keepdims=True),
                                            jnp.max(sm, axis=1, keepdims=True)),
                                jnp.max(sd, axis=1, keepdims=True))
                ee, em, ed = jnp.exp(se - m), jnp.exp(sm - m), jnp.exp(sd - m)
                l = (jnp.sum(ee, axis=1, keepdims=True) + jnp.sum(em, axis=1, keepdims=True)
                     + jnp.sum(ed, axis=1, keepdims=True))
                o = (jnp.dot(ee.astype(BF16), v[:bq], preferred_element_type=F32)
                     + jnp.dot(em.astype(BF16), v[bq:nb * bq], preferred_element_type=F32)
                     + jnp.dot(ed.astype(BF16), v[nb * bq:], preferred_element_type=F32))
            outs.append((o * (1.0 / l)).astype(BF16))
        o_ref[...] = jnp.concatenate(outs, axis=1)

    @pl.when(i < nb)
    def _():
        body(True)

    @pl.when(i >= nb)
    def _():
        body(False)


def sliding_attention(q, k, v, head_dim, group):
    """q: [B, T, Hq*D], k/v: [B, T, Hkv*D] (bf16, post-norm/rope). Returns [B, T, Hq*D]."""
    batch, tokens, qw = q.shape
    kv_heads = k.shape[-1] // head_dim
    bq = BQ
    nb = WINDOW // bq
    tp = -(-tokens // bq) * bq
    tp = max(tp, (nb + 1) * bq)
    if tp != tokens:
        pad = ((0, 0), (0, tp - tokens), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    nq = tp // bq
    gw = group * head_dim
    kernel = functools.partial(_attn_kernel, bq=bq, nb=nb, head_dim=head_dim, group=group)
    extra = {}
    if jax.default_backend() != "tpu":
        extra["interpret"] = pltpu.InterpretParams()
    out = pl.pallas_call(
        kernel,
        grid=(batch, kv_heads, nq),
        in_specs=[
            pl.BlockSpec((None, bq, gw), lambda b, g, i: (b, i, g)),
            pl.BlockSpec((None, tp, head_dim), lambda b, g, i: (b, 0, g)),
            pl.BlockSpec((None, tp, head_dim), lambda b, g, i: (b, 0, g)),
        ],
        out_specs=pl.BlockSpec((None, bq, gw), lambda b, g, i: (b, i, g)),
        out_shape=jax.ShapeDtypeStruct((batch, tp, qw), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **extra,
    )(q, k, v)
    if tp != tokens:
        out = out[:, :tokens]
    return out


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    group = q_heads // kv_heads
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope_tokens_major(q)
    k = rope_tokens_major(k)

    attn = sliding_attention(q.reshape(batch, tokens, q_heads * head_dim),
                             k.reshape(batch, tokens, kv_heads * head_dim),
                             v.reshape(batch, tokens, kv_heads * head_dim), head_dim, group)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
