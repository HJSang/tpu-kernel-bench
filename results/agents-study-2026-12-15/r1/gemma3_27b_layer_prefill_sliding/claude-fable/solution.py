"""Gemma-3 sliding decoder layer (prefill): XLA matmuls, attention restricted to the 1024-key band.

The baseline scores every query against every key (tokens x tokens per head) and masks; its softmax
passes are HBM-bound. Here queries are cut into blocks of BLOCK tokens and each block only sees the
BLOCK + 1024 keys that can fall inside its sliding windows, so the score/softmax/probs tensors shrink
from 32*T*T to 32*T*(BLOCK+1024) elements. The two query heads that share a KV head are stacked into one
matmul. All rounding points match the baseline (bf16 operands, f32 accumulation, f32 softmax).
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
WINDOW = 1024
BLOCK = 512  # must divide WINDOW
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    """x: [batch, tokens, heads, dim]; positions run along axis 1."""
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[1], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[None, :, None, :]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def banded_attention(q, k, v):
    """q: [b, T, QH, D], k/v: [b, T, KH, D] (bf16, post-RoPE q/k). Returns [b, T, QH*D] bf16."""
    b, tokens, q_heads, d = q.shape
    kv_heads = k.shape[2]
    group = q_heads // kv_heads
    blk = BLOCK
    n = -(-tokens // blk)
    padded = n * blk
    back = WINDOW // blk          # earlier blocks a query block can see
    span = (back + 1) * blk       # keys visible to one query block

    # Queries: [b, KH, n, group*blk, D]; the heads sharing a KV head are stacked along the row axis.
    qb = jnp.pad(q, ((0, 0), (0, padded - tokens), (0, 0), (0, 0)))
    qb = qb.reshape(b, n, blk, kv_heads, group, d).transpose(0, 3, 1, 4, 2, 5)
    qb = qb.reshape(b, kv_heads, n, group * blk, d)

    def windows(z):
        # Window slot j of block m holds key m*blk - WINDOW + j (zeros where that is out of range).
        zp = jnp.pad(z, ((0, 0), (WINDOW, padded - tokens), (0, 0), (0, 0)))
        zb = zp.transpose(0, 2, 1, 3).reshape(b, kv_heads, n + back, blk, d)
        return jnp.concatenate([zb[:, :, i:i + n] for i in range(back + 1)], axis=3)

    kw, vw = windows(k), windows(v)   # [b, KH, n, span, D]

    scores = jnp.einsum("bhnqd,bhnsd->bhnqs", qb, kw, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(168 ** -0.5, BF16)
    scores = scores.reshape(b, kv_heads, n, group, blk, span)

    i = jnp.arange(blk, dtype=jnp.int32)[None, :, None]
    j = jnp.arange(span, dtype=jnp.int32)[None, None, :]
    m = jnp.arange(n, dtype=jnp.int32)[:, None, None]
    # key = m*blk - WINDOW + j, query = m*blk + i; allowed: query-1023 <= key <= query and key >= 0.
    allowed = (j > i) & (j <= i + WINDOW) & (j + m * blk >= WINDOW)   # [n, blk, span]
    scores = jnp.where(allowed[:, None], scores, -jnp.inf)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    probs = probs.reshape(b, kv_heads, n, group * blk, span)

    out = jnp.einsum("bhnqs,bhnsd->bhnqd", probs, vw, preferred_element_type=F32).astype(BF16)
    out = out.reshape(b, kv_heads, n, group, blk, d).transpose(0, 2, 4, 1, 3, 5)
    return out.reshape(b, padded, q_heads * d)[:, :tokens]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = rms(mm(a, wq).reshape(batch, tokens, q_heads, head_dim), q_norm)
    k = rms(mm(a, wk).reshape(batch, tokens, kv_heads, head_dim), k_norm)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(q)
    k = rope(k)

    attn = banded_attention(q, k, v)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
