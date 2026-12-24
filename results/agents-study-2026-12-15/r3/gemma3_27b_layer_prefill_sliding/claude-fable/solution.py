"""Gemma-3 sliding decoder layer (prefill): plain JAX/XLA with block-banded sliding-window attention.

The baseline scores every query against every key (tokens x tokens per head) and masks. Here the
sequence is cut into blocks of WINDOW=1024 tokens. A query at local position i of block n may see
exactly the keys j <= i of block n and the keys j > i of block n-1: the two masks are complementary,
so the 1024 visible keys form a circular window and the softmax runs over a [.., 1024] row instead
of a [.., tokens] row. Rounding points (bf16 scores, bf16 scale, f32 softmax, bf16 probabilities,
f32-accumulated matmuls) are the baseline's. Everything outside attention keeps the baseline's path.
"""
import ml_dtypes
import numpy as np

import jax
import jax.numpy as jnp

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope_tables(tokens, dim):
    """bf16 cos/sin tables [tokens, 1, dim], built on the host at trace time (shape-only constants)."""
    j = np.arange(0, dim, 2, dtype=np.float32)
    inv = (1.0 / (10000.0 ** (j / dim))).astype(np.float32)
    angle = np.arange(tokens, dtype=np.float32)[:, None] * inv[None, :]
    angle = np.concatenate([angle, angle], axis=-1)
    cos = np.cos(angle).astype(ml_dtypes.bfloat16)[:, None, :]
    sin = np.sin(angle).astype(ml_dtypes.bfloat16)[:, None, :]
    return jnp.asarray(cos), jnp.asarray(sin)


def rope(x, cos, sin):
    """x: [batch, tokens, heads, dim] bf16."""
    dim = x.shape[-1]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def sliding_attention(q, k, v):
    """q [B,T,QH,D], k/v [B,T,KH,D] bf16 -> attention output [B,T,QH,D] bf16."""
    batch, tokens, q_heads, dim = q.shape
    kv_heads = k.shape[2]
    group = q_heads // kv_heads
    w = WINDOW
    nblk = -(-tokens // w)
    padded = nblk * w
    if padded != tokens:
        # Zero padding at the end: causal masking keeps padded keys away from every real query.
        pad = ((0, 0), (0, padded - tokens), (0, 0), (0, 0))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    nb = batch * nblk

    qi = jnp.arange(group * w)[:, None] % w
    kj = jnp.arange(w)[None, :]
    cur = (kj <= qi)[None]                                    # [1, G*W, W]: key j is in this block
    has_prev = (jnp.arange(nb) % nblk > 0)[:, None, None]     # [NB, 1, 1]: block has a predecessor
    allowed = cur | has_prev
    scale = jnp.asarray(168 ** -0.5, BF16)
    zero_blk = jnp.zeros((batch, 1, w, dim), BF16)
    zero = jnp.zeros((), BF16)

    def blocks(t):
        """[B, padded, D] -> this block's rows and the previous block's rows, each [NB, W, D]."""
        b = t.reshape(batch, nblk, w, dim)
        prev = jnp.concatenate([zero_blk, b[:, :-1]], axis=1)
        return b.reshape(nb, w, dim), prev.reshape(nb, w, dim)

    heads = []
    for h in range(kv_heads):
        qh = q[:, :, h * group:(h + 1) * group]                                    # [B, padded, G, D]
        qh = qh.reshape(batch, nblk, w, group, dim).transpose(0, 1, 3, 2, 4).reshape(nb, group * w, dim)
        k_cur, k_prev = blocks(k[:, :, h])
        v_cur, v_prev = blocks(v[:, :, h])
        s_cur = jnp.einsum("nqd,nkd->nqk", qh, k_cur, preferred_element_type=F32)   # [NB, G*W, W]
        s_prev = jnp.einsum("nqd,nkd->nqk", qh, k_prev, preferred_element_type=F32)
        scores = jnp.where(cur, s_cur, s_prev).astype(BF16) * scale
        scores = jnp.where(allowed, scores, -jnp.inf).astype(F32)
        e = jnp.exp(scores - jnp.max(scores, axis=-1, keepdims=True))
        probs = (e * (1.0 / jnp.sum(e, axis=-1, keepdims=True))).astype(BF16)       # [NB, G*W, W]
        o = (jnp.einsum("nqk,nkd->nqd", jnp.where(cur, probs, zero), v_cur, preferred_element_type=F32)
             + jnp.einsum("nqk,nkd->nqd", jnp.where(cur, zero, probs), v_prev, preferred_element_type=F32))
        o = o.astype(BF16).reshape(batch, nblk, group, w, dim).transpose(0, 1, 3, 2, 4)   # [B, nblk, W, G, D]
        heads.append(o.reshape(batch, padded, group, dim))
    attn = jnp.concatenate(heads, axis=2)
    return attn[:, :tokens]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    cos, sin = rope_tables(tokens, head_dim)
    q = rope(q, cos, sin)
    k = rope(k, cos, sin)

    attn = sliding_attention(q, k, v)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
