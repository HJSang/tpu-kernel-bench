"""Gemma-3 sliding decoder layer for TPU v7x: banded (block-windowed) attention, plain JAX/XLA.

The baseline scores every query against every key ([T, T] per head) and masks all but 1024 keys.
Here queries are cut into blocks of BLOCK tokens; block n only needs keys
[n*BLOCK - 1024, n*BLOCK + BLOCK), so each head costs T * (1024 + BLOCK) scores instead of T * T.
The two query heads that share a KV head are stacked along the query axis, so K and V windows are
built once per KV head. Everything else follows the baseline's operations and rounding points.
"""
import numpy as np
import jax
import jax.numpy as jnp

EPS = 1e-6
WINDOW = 1024
BLOCK = 256  # query tokens per block; must divide WINDOW
F32 = jnp.float32
BF16 = jnp.bfloat16


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    """x: [batch, tokens, heads, dim] (bf16)."""
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[1], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos = jnp.cos(angle).astype(BF16)[None, :, None, :]
    sin = jnp.sin(angle).astype(BF16)[None, :, None, :]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def banded_attention(q, k, v, group):
    """q: [b, T, kv*group, d] post-RoPE; k, v: [b, T, kv, d]. Returns [b, T, kv*group*d] (bf16)."""
    batch, tokens, kv_heads, dim = k.shape
    blk = BLOCK
    nblk = -(-tokens // blk)
    padded = nblk * blk
    back = WINDOW // blk  # earlier blocks a query block can see
    kwin = WINDOW + blk  # keys per window

    # Queries: [b, nblk, kv, group*blk, d]; the query heads of one KV head share its window.
    qb = jnp.pad(q, ((0, 0), (0, padded - tokens), (0, 0), (0, 0)))
    qb = qb.reshape(batch, nblk, blk, kv_heads, group, dim).transpose(0, 1, 3, 4, 2, 5)
    qb = qb.reshape(batch, nblk, kv_heads, group * blk, dim)

    def windows(t):
        # Window n holds keys n*blk - WINDOW .. n*blk + blk - 1 (zero rows where there is no token).
        t = jnp.pad(t, ((0, 0), (WINDOW, padded - tokens), (0, 0), (0, 0)))
        t = t.reshape(batch, nblk + back, blk, kv_heads, dim).transpose(0, 1, 3, 2, 4)
        return jnp.concatenate([t[:, j:j + nblk] for j in range(back + 1)], axis=3)

    kw, vw = windows(k), windows(v)  # [b, nblk, kv, kwin, d]

    # Key j of window n is token n*blk - WINDOW + j; query i of block n is token n*blk + i.
    # Allowed: query - 1023 <= key <= query  <=>  i < j <= i + WINDOW, and the key must exist.
    i = (np.arange(group * blk) % blk)[:, None]
    j = np.arange(kwin)[None, :]
    band = (j > i) & (j <= i + WINDOW)  # [group*blk, kwin]
    exists = (np.arange(nblk)[:, None] * blk - WINDOW + np.arange(kwin)[None, :]) >= 0  # [nblk, kwin]
    allowed = jnp.asarray(band)[None, None, None] & jnp.asarray(exists)[None, :, None, None, :]

    scores = jnp.einsum("bnhqd,bnhkd->bnhqk", qb, kw, preferred_element_type=F32).astype(BF16)
    scores = scores * jnp.asarray(168 ** -0.5, BF16)
    scores = jnp.where(allowed, scores, -jnp.inf)
    probs = jax.nn.softmax(scores.astype(F32), axis=-1).astype(BF16)
    out = jnp.einsum("bnhqk,bnhkd->bnhqd", probs, vw, preferred_element_type=F32).astype(BF16)

    out = out.reshape(batch, nblk, kv_heads, group, blk, dim).transpose(0, 1, 4, 2, 3, 5)
    return out.reshape(batch, padded, kv_heads * group * dim)[:, :tokens]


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

    attn = banded_attention(q, k, v, group)
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
