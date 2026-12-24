"""Gemma-3 sliding-attention decoder layer (prefill), blocked sliding-window attention.

The baseline computes, for every query head, a full [tokens, tokens] score matrix and masks it down to
the 1024-token window: ~tokens/1024 times more score/PV work than the window needs, with a large f32
score tensor materialized in HBM.  Here the query axis is cut into blocks of BQ=512, so a query block
sees at most BQ+1023 positions, i.e. exactly three aligned 512-blocks of keys (far = triangle, middle =
dense, near = causal).  Masking, softmax and the PV product run per block, so the score tensor is 3x
smaller and the flops drop by ~5x at 8192 tokens.  Everything else (norms, projections, MLP) keeps the
baseline's shapes, bf16 roundings and float32 accumulation.
"""
import jax
import jax.numpy as jnp

EPS = 1e-6
WINDOW = 1024
F32 = jnp.float32
BF16 = jnp.bfloat16
SCALE = 168.0 ** -0.5
MASK_VALUE = -1.0e30
BQ = 512
SPAN = 3 * BQ


def mm(a, w):
    return jnp.dot(a.astype(BF16), w, preferred_element_type=F32).astype(BF16)


def rms(x, weight):
    xf = x.astype(F32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y * (1.0 + weight.astype(F32))).astype(BF16)


def rope(x):
    """x: [heads, tokens, dim] -> full-width rotate-half RoPE, local theta 10000."""
    dim = x.shape[-1]
    inv = (10000.0 ** (-jnp.arange(0, dim, 2, dtype=F32) / dim)).astype(F32)
    angle = jnp.arange(x.shape[-2], dtype=F32)[:, None] * inv[None, :]
    angle = jnp.concatenate([angle, angle], axis=-1)
    cos, sin = jnp.cos(angle).astype(BF16)[None, None], jnp.sin(angle).astype(BF16)[None, None]
    rotated = jnp.concatenate([-x[..., dim // 2:], x[..., :dim // 2]], axis=-1)
    return x * cos + rotated * sin


def sliding_attention(q, k, v):
    """q: [tokens, 32, 128], k/v: [tokens, 16, 128] -> [tokens, 32, 128] bf16."""
    tokens, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    group = q_heads // kv_heads
    nblk = -(-tokens // BQ)
    padded = nblk * BQ

    kv_index = (jnp.arange(q_heads) // group).astype(jnp.int32)
    if padded != tokens:
        q = jnp.concatenate([q, jnp.zeros((padded - tokens, q_heads, head_dim), q.dtype)], axis=0)
    qh = q.reshape(nblk, BQ, q_heads, head_dim).transpose(2, 0, 1, 3)  # [H, nblk, BQ, D]

    # head-major, with 2*BQ zero blocks in front so that tile i covers old positions (i-2)*BQ..(i+1)*BQ-1
    kh = jnp.take(k, kv_index, axis=1).transpose(1, 0, 2)  # [H, tokens, D]
    vh = jnp.take(v, kv_index, axis=1).transpose(1, 0, 2)
    if padded != tokens:
        pad = jnp.zeros((q_heads, padded - tokens, head_dim), q.dtype)
        kh = jnp.concatenate([kh, pad], axis=1)
        vh = jnp.concatenate([vh, pad], axis=1)
    pad2 = jnp.zeros((q_heads, 2 * BQ, head_dim), q.dtype)
    kh = jnp.concatenate([pad2, kh], axis=1)  # [H, 2*BQ + padded, D]
    vh = jnp.concatenate([pad2, vh], axis=1)

    rows = jax.lax.broadcasted_iota(jnp.int32, (BQ, SPAN), 0)
    cols = jax.lax.broadcasted_iota(jnp.int32, (BQ, SPAN), 1)

    outs = []
    for i in range(nblk):
        start = i * BQ
        ktile = kh[:, start:start + SPAN, :]
        vtile = vh[:, start:start + SPAN, :]
        qpos = rows + i * BQ
        kpos = cols + (i - 2) * BQ
        allowed = (kpos >= qpos - (WINDOW - 1)) & (kpos <= qpos) & (kpos >= 0)
        s = jnp.einsum("hqd,hkd->hqk", qh[:, i], ktile, preferred_element_type=F32)
        # same rounding points as HF / the float64 oracle: bf16 scores, bf16 scale, then f32 softmax
        s = s.astype(BF16) * jnp.asarray(SCALE, BF16)
        s = jnp.where(allowed[None], s, jnp.asarray(MASK_VALUE, BF16)).astype(F32)
        s = s - jnp.max(s, axis=-1, keepdims=True)
        p = jnp.exp(s)
        p = (p / jnp.sum(p, axis=-1, keepdims=True)).astype(BF16)
        outs.append(jnp.einsum("hqk,hkd->hqd", p, vtile, preferred_element_type=F32))
    acc = jnp.stack(outs, axis=1)  # [H, nblk, BQ, D]
    acc = acc.transpose(1, 2, 0, 3).reshape(padded, q_heads * head_dim)
    return acc.astype(BF16)[:tokens]


def run(x, input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm,
        q_norm, k_norm, wq, wk, wv, wo, w_gate, w_up, w_down):
    batch, tokens, hidden = x.shape
    head_dim = q_norm.shape[0]
    q_heads, kv_heads = wq.shape[1] // head_dim, wk.shape[1] // head_dim
    a = rms(x, input_norm)
    q = mm(a, wq).reshape(batch, tokens, q_heads, head_dim)
    k = mm(a, wk).reshape(batch, tokens, kv_heads, head_dim)
    v = mm(a, wv).reshape(batch, tokens, kv_heads, head_dim)
    q = rope(rms(q, q_norm).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
    k = rope(rms(k, k_norm).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)

    flat_q = q.reshape(batch, tokens, q_heads, head_dim)
    flat_k = k.reshape(batch, tokens, kv_heads, head_dim)
    flat_v = v.reshape(batch, tokens, kv_heads, head_dim)
    attn = jnp.stack([sliding_attention(flat_q[b], flat_k[b], flat_v[b]) for b in range(batch)])
    projected = mm(attn.reshape(batch * tokens, q_heads * head_dim), wo).reshape(batch, tokens, hidden)
    h = x + rms(projected, post_attention_norm)
    residual = h
    m = rms(h, pre_ffn_norm)
    gate, up = mm(m, w_gate), mm(m, w_up)
    gelu = jax.nn.gelu(gate, approximate=True)
    feedforward = mm(gelu * up, w_down)
    return residual + rms(feedforward, post_ffn_norm), k, v
