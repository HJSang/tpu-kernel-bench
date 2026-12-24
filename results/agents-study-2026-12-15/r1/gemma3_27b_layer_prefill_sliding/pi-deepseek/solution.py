"""Gemma-3-27B sliding decoder layer, prefill: plain JAX matmuls + splash (Pallas) window attention.

Everything except the attention is the baseline's plain-JAX path (bf16 operands, f32 accumulation, HF's
bf16 rounding points). The dense 32-head [tokens, tokens] softmax of the baseline is replaced by the
splash-attention Pallas kernel driven by a lazy sliding-window mask, so only the 1024-wide band is
computed and the softmax never reaches HBM.
"""
import jax
import jax.numpy as jnp
import numpy as np

from jax.experimental.pallas.ops.tpu import splash_attention as sa

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = 168 ** -0.5
# splash attention runs the Pallas kernel on a TPU and in TPU interpret mode on a CPU.
ON_TPU = jax.default_backend() == "tpu"
INTERPRET = False if ON_TPU else True


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    """x: [batch, heads, tokens, head_dim] -> rotate-half RoPE, as the baseline computes it."""
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos, sin = jnp.cos(angle).astype(BF16)[None, None], jnp.sin(angle).astype(BF16)[None, None]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


_BLOCK = sa.BlockSizes(block_q=256, block_kv=128, block_kv_compute=128)


def window_attention(q, k, v):
    """q: [batch, tokens, q_heads, d], k/v: [batch, tokens, kv_heads, d] (bf16).

    Sliding-window causal attention (window 1024 including the current token), scores scaled by
    `SCALE` = 1/sqrt(168), softmax in float32, output rounded to bf16, as in the reference.
    """
    batch, tokens = q.shape[0], q.shape[1]
    q_heads = q.shape[2]
    bq, bkv = _BLOCK.block_q, _BLOCK.block_kv
    pad = (-tokens) % bq
    padded = ((tokens + pad) // bq) * bq
    mask = sa.LocalMask((padded, padded), (WINDOW - 1, 0), 0, shard_count=1)
    kernel = sa.make_splash_mha_single_device(
        sa.MultiHeadMask([mask] * q_heads), block_sizes=_BLOCK, interpret=INTERPRET)
    outs = []
    for i in range(batch):
        qs = (q[i].astype(F32) * np.float32(SCALE)).astype(BF16)
        qs = jnp.transpose(qs, (1, 0, 2))
        ks = jnp.transpose(k[i], (1, 0, 2))
        vs = jnp.transpose(v[i], (1, 0, 2))
        if pad:
            qs = jnp.pad(qs, ((0, 0), (0, pad), (0, 0)))
            ks = jnp.pad(ks, ((0, 0), (0, pad), (0, 0)))
            vs = jnp.pad(vs, ((0, 0), (0, pad), (0, 0)))
        o = kernel(qs, ks, vs)[:, :tokens]           # [q_heads, tokens, d] bf16
        outs.append(jnp.transpose(o, (1, 0, 2)))
    return jnp.stack(outs) if batch > 1 else outs[0][None]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    k = rope(k.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)

    attn = window_attention(q, k, v)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    feedforward = mm(jax.nn.gelu(gate, approximate=True) * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
