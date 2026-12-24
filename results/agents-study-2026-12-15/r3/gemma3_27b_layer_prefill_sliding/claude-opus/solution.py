"""Gemma-3 sliding layer: XLA projections/MLP + Pallas sliding-window attention kernel."""
import functools

import jax
import ml_dtypes
import numpy as np
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
TQ = 256


def _interp():
    if jax.default_backend() != "tpu":
        return dict(interpret=pltpu.InterpretParams())
    return {}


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


def _attn_kernel(q_ref, k_ref, v_ref, o_ref, *, tq, win, group, hd, scale):
    i = pl.program_id(1)
    start = jnp.maximum(i * tq - (win - tq), 0)
    start = pl.multiple_of(start, tq)
    k = k_ref[pl.ds(start, win), :]
    v = v_ref[pl.ds(start, win), :]
    qpos = i * tq + jax.lax.broadcasted_iota(jnp.int32, (tq, win), 0)
    kpos = start + jax.lax.broadcasted_iota(jnp.int32, (tq, win), 1)
    allowed = (kpos <= qpos) & (kpos > qpos - WINDOW)
    for j in range(group):
        qh = q_ref[:, j * hd:(j + 1) * hd]
        s = jax.lax.dot_general(qh, k, (((1,), (1,)), ((), ())),
                                preferred_element_type=F32)
        s = s.astype(BF16).astype(F32) * scale
        s = s.astype(BF16).astype(F32)
        s = jnp.where(allowed, s, -jnp.inf)
        mx = jnp.max(s, axis=-1, keepdims=True)
        e = jnp.exp(s - mx)
        l = jnp.sum(e, axis=-1, keepdims=True)
        p = (e * (1.0 / l)).astype(BF16)
        o = jnp.dot(p, v, preferred_element_type=F32)
        o_ref[:, j * hd:(j + 1) * hd] = o.astype(BF16)


def sliding_attention(q, k, v, q_heads, kv_heads, hd):
    """q: [Tp, q_heads*hd], k/v: [Tp, kv_heads*hd] (Tp multiple of TQ). Returns [Tp, q_heads*hd]."""
    tp = q.shape[0]
    group = q_heads // kv_heads
    tq = TQ
    win = min(WINDOW + tq, tp)
    nq = tp // tq
    scale = float(np.float32(ml_dtypes.bfloat16(168 ** -0.5)))
    kern = functools.partial(_attn_kernel, tq=tq, win=win, group=group, hd=hd, scale=scale)
    return pl.pallas_call(
        kern,
        grid=(kv_heads, nq),
        in_specs=[
            pl.BlockSpec((tq, group * hd), lambda h, i: (i, h)),
            pl.BlockSpec((tp, hd), lambda h, i: (0, h)),
            pl.BlockSpec((tp, hd), lambda h, i: (0, h)),
        ],
        out_specs=pl.BlockSpec((tq, group * hd), lambda h, i: (i, h)),
        out_shape=jax.ShapeDtypeStruct((tp, q_heads * hd), BF16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary"),
            vmem_limit_bytes=48 * 1024 * 1024),
        **_interp(),
    )(q, k, v)


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    hd = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // hd, wk.shape[1] // hd
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, hd), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, hd), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, hd)
    q = rope(q)
    k = rope(k)

    tp = -(-tokens // TQ) * TQ
    pad = tp - tokens
    outs = []
    for b in range(batch):
        qb = q[b].reshape(tokens, q_heads * hd)
        kb = k[b].reshape(tokens, kv_heads * hd)
        vb = v[b].reshape(tokens, kv_heads * hd)
        if pad:
            qb = jnp.pad(qb, ((0, pad), (0, 0)))
            kb = jnp.pad(kb, ((0, pad), (0, 0)))
            vb = jnp.pad(vb, ((0, pad), (0, 0)))
        ob = sliding_attention(qb, kb, vb, q_heads, kv_heads, hd)
        outs.append(ob[:tokens])
    attn = jnp.stack(outs, axis=0)
    projected = mm(attn.reshape(batch * tokens, q_heads * hd), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
