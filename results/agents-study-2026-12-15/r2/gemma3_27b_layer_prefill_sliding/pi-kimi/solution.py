"""Gemma-3 sliding decoder layer with a block-sparse Pallas attention kernel."""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
BQ = 128
BK = BQ + WINDOW


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos, sin = jnp.cos(angle).astype(BF16)[None, None], jnp.sin(angle).astype(BF16)[None, None]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def _attention_kernel(q_ref, k_ref, v_ref, out_ref):
    qb = pl.program_id(2)
    q = q_ref[0].reshape(2 * BQ, q_ref.shape[-1])
    k_start = jnp.maximum(qb * BQ - WINDOW, 0)
    k = k_ref[0, 0, pl.ds(k_start, BK), :]
    v = v_ref[0, 0, pl.ds(k_start, BK), :]

    scores = jnp.dot(q, k.T, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(168 ** -0.5, BF16)
    qi = qb * BQ + jnp.arange(BQ)
    qi = jnp.concatenate([qi, qi])
    ki = k_start + jnp.arange(BK)
    allowed = (ki[None, :] <= qi[:, None]) & (ki[None, :] > qi[:, None] - WINDOW)
    scores = jnp.where(allowed, scores, -jnp.inf).astype(F32)
    scores = scores - jnp.max(scores, axis=1, keepdims=True)
    probs = jnp.exp(scores)
    probs = (probs / jnp.sum(probs, axis=1, keepdims=True)).astype(BF16)
    out = jnp.dot(probs, v, preferred_element_type=F32).astype(BF16)
    out_ref[0] = out.reshape(2, BQ, out.shape[-1])


def sliding_attention(q, k, v, tokens):
    batch, heads, padded, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    grid = (batch, kv_heads, padded // BQ)

    def q_map(b, h, qb):
        return b, h, qb, 0

    def kv_map(b, h, qb):
        return b, h, 0, 0

    kwargs = {} if jax.default_backend() == "tpu" else {"interpret": pltpu.InterpretParams()}
    return pl.pallas_call(
        _attention_kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((1, group, BQ, dim), q_map),
            pl.BlockSpec((1, 1, padded, dim), kv_map),
            pl.BlockSpec((1, 1, padded, dim), kv_map),
        ],
        out_specs=pl.BlockSpec((1, group, BQ, dim), q_map),
        out_shape=jax.ShapeDtypeStruct((batch, heads, padded, dim), BF16),
        **kwargs,
    )(q, k, v)


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q.transpose(0, 2, 1, 3))
    k = rope(k.transpose(0, 2, 1, 3))
    v = v.transpose(0, 2, 1, 3)

    padded = ((tokens + BQ - 1) // BQ) * BQ
    qp = jnp.pad(q, ((0, 0), (0, 0), (0, padded - tokens), (0, 0)))
    kp = jnp.pad(k, ((0, 0), (0, 0), (0, padded - tokens), (0, 0)))
    vp = jnp.pad(v, ((0, 0), (0, 0), (0, padded - tokens), (0, 0)))
    attn = sliding_attention(qp, kp, vp, tokens)[:, :, :tokens]
    attn = attn.transpose(0, 2, 1, 3).reshape(batch * tokens, q_heads * head_dim)

    projected = mm(attn, wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3)
