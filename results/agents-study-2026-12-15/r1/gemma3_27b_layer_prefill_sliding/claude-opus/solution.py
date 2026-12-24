"""Gemma-3 sliding decoder layer: XLA projections + Pallas banded (sliding-window) attention."""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
TQ = 256


def _interpret():
    return {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    # x: [b, t, h, d]
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[1], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[None, :, None, :]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def _attn_kernel(q_ref, k_ref, v_ref, o_ref, *, tq, slab, tp, group, hd):
    i = pl.program_id(1)
    q0 = i * tq
    start = jnp.clip(q0 + tq - slab, 0, tp - slab)
    start = pl.multiple_of(start, tq)
    k = k_ref[pl.ds(start, slab), :]
    v = v_ref[pl.ds(start, slab), :]
    qpos = q0 + jax.lax.broadcasted_iota(jnp.int32, (tq, slab), 0)
    kpos = start + jax.lax.broadcasted_iota(jnp.int32, (tq, slab), 1)
    allowed = (kpos <= qpos) & (kpos > qpos - WINDOW)
    scale = jnp.asarray(168 ** -0.5, BF16).astype(F32)
    for h in range(group):
        q = q_ref[:, h * hd:(h + 1) * hd]
        s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=F32)
        s = s.astype(BF16).astype(F32)
        s = (s * scale).astype(BF16).astype(F32)
        s = jnp.where(allowed, s, -jnp.inf)
        mx = jnp.max(s, axis=-1, keepdims=True)
        e = jnp.exp(s - mx)
        den = jnp.sum(e, axis=-1, keepdims=True)
        p = (e / den).astype(BF16)
        o = jnp.dot(p, v, preferred_element_type=F32)
        o_ref[:, h * hd:(h + 1) * hd] = o.astype(BF16)


def sliding_attention(q2, k2, v2, kv_heads, group, hd):
    """q2: [Tp, H*hd], k2/v2: [Tp, KV*hd] (bf16, Tp multiple of TQ). Returns [Tp, H*hd]."""
    tp = q2.shape[0]
    tq = TQ
    slab = min(tq + WINDOW, tp)
    kern = functools.partial(_attn_kernel, tq=tq, slab=slab, tp=tp, group=group, hd=hd)
    return pl.pallas_call(
        kern,
        grid=(kv_heads, tp // tq),
        in_specs=[
            pl.BlockSpec((tq, group * hd), lambda g, i: (i, g)),
            pl.BlockSpec((tp, hd), lambda g, i: (0, g)),
            pl.BlockSpec((tp, hd), lambda g, i: (0, g)),
        ],
        out_specs=pl.BlockSpec((tq, group * hd), lambda g, i: (i, g)),
        out_shape=jax.ShapeDtypeStruct(q2.shape, BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interpret(),
    )(q2, k2, v2)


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
    q = rope(q)
    k = rope(k)

    tp = -(-tokens // TQ) * TQ
    pad = tp - tokens
    outs = []
    for b in range(batch):
        q2 = q[b].reshape(tokens, q_heads * head_dim)
        k2 = k[b].reshape(tokens, kv_heads * head_dim)
        v2 = v[b].reshape(tokens, kv_heads * head_dim)
        if pad:
            q2 = jnp.pad(q2, ((0, pad), (0, 0)))
            k2 = jnp.pad(k2, ((0, pad), (0, 0)))
            v2 = jnp.pad(v2, ((0, pad), (0, 0)))
        o = sliding_attention(q2, k2, v2, kv_heads, group, head_dim)
        outs.append(o[:tokens])
    attn = jnp.stack(outs, axis=0)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
